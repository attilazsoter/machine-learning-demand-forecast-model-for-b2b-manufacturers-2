"""Step 8.3: one consolidated end-to-end scenario over the REAL pipeline.

train.main() - the actual entry point - runs over the actual training-role
connection path (data_io.connect(role="role_training") with synthetic
credentials against the disposable serving database). Administrative access is
used only for fixture provisioning and independent verification assertions.
The scenario spans the whole Step 8.2/8.3 chain: publication, candidate
registration, artifacts, provenance, audit, the dirty-tree deployment gate,
promotion, registry-gated production serving and the comparative marts."""

import hashlib

import psycopg
import pytest
from test_serving_registry_gated_db import (
    _admin,
    _comparative_models,
    _connect_role,
    _production_identity,
    _promote,
    _publish_run,
    _registry_id,
    _served_run_ids,
)

from demand_forecast import train

pytestmark = pytest.mark.usefixtures("unpromoted_warehouse")


def _active_identity(admin):
    row = admin.execute(
        "select run_id, model_name from forecast_output.model_registry where status = 'active'"
    ).fetchone()
    return None if row is None else (row[0], row[1])


class TestConsolidatedEndToEnd:
    def test_real_entry_point_through_registry_gated_serving(
        self, unpromoted_warehouse, monkeypatch, tmp_path
    ):
        serving = unpromoted_warehouse
        info = serving["conninfo"]
        # isolated env: the repo's real .env must never be discovered or loaded
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("SUPABASE_HOST", info["host"])
        monkeypatch.setenv("SUPABASE_PORT", str(info["port"]))
        monkeypatch.setenv("SUPABASE_DB", info["dbname"])
        monkeypatch.setenv("SUPABASE_SSLMODE", "disable")
        monkeypatch.setenv("SUPABASE_TRAINING_PASSWORD", serving["role_passwords"]["role_training"])

        admin = _admin(serving)
        active_before = _active_identity(admin)
        staging_before = admin.execute("select count(*) from publication_staging.lines").fetchone()[
            0
        ]
        admin.close()

        # the REAL entry point over the REAL training-role connection path
        assert train.main(["--allow-dirty"]) == 0

        admin = _admin(serving)
        dirty_run = admin.execute(
            "select run_id from forecast_output.forecast_runs "
            "group by run_id order by max(trained_at) desc limit 1"
        ).fetchone()[0]
        runs = admin.execute(
            "select model_name from forecast_output.forecast_runs where run_id = %s",
            (dirty_run,),
        ).fetchall()
        assert {name for (name,) in runs} == {
            "seasonal_naive",
            "ridge_log1p",
            "hist_gradient_boosting",
        }
        statuses = dict(
            admin.execute(
                "select model_name, status from forecast_output.model_registry where run_id = %s",
                (dirty_run,),
            ).fetchall()
        )
        assert statuses == {
            "ridge_log1p": "candidate",
            "hist_gradient_boosting": "candidate",
        }
        # provenance recorded on the registry card - the dirty flag matches the
        # AMBIENT repository state (dirty during local development, clean in a
        # CI checkout), so this assertion holds in both environments
        ambient_dirty = bool(train._git_output(["status", "--porcelain"], train._REPO_ROOT))
        git_dirty, generator_version, dependency_lock_sha = admin.execute(
            "select git_dirty, generator_version, dependency_lock_sha "
            "from forecast_output.v_model_registry_metadata "
            "where run_id = %s and model_name = 'ridge_log1p'",
            (dirty_run,),
        ).fetchone()
        assert git_dirty is ambient_dirty
        assert generator_version == train.GENERATOR_VERSION
        assert (
            dependency_lock_sha
            == hashlib.sha256((train._REPO_ROOT / "uv.lock").read_bytes()).hexdigest()
        )
        # artifacts internally consistent: stored checksum == sha256(stored bytes)
        assert (
            admin.execute(
                "select count(*) from forecast_output.model_artifacts "
                "where run_id = %s and artifact_sha256 = encode(sha256(artifact), 'hex')",
                (dirty_run,),
            ).fetchone()[0]
            == 2
        )
        # audit: one 'registered' record per candidate
        assert (
            admin.execute(
                "select count(*) from forecast_output.registry_audit a "
                "join forecast_output.model_registry r on r.registry_id = a.registry_id "
                "where r.run_id = %s and a.action = 'registered'",
                (dirty_run,),
            ).fetchone()[0]
            == 2
        )
        # the staging loading dock was fully consumed inside the publication
        assert (
            admin.execute("select count(*) from publication_staging.lines").fetchone()[0]
            == staging_before
        )
        # candidate publication neither promoted nor changed the active model
        assert _active_identity(admin) == active_before

        # the dirty-tree candidate is DEPLOYMENT-INELIGIBLE: the promotion gate
        # refuses it. The dirty state is DETERMINISTIC (a temporary snapshot
        # repository with an uncommitted modification), independent of the
        # ambient repository, so this refusal is verified in clean CI checkouts
        # and dirty development trees alike
        from provenance_fixtures import dirty_tree_provenance

        conn = _connect_role(serving, "role_training")
        snapshot = train.load_snapshot(conn)
        conn.close()
        dirty_handle = _publish_run(
            serving,
            provenance=dirty_tree_provenance(snapshot, tmp_path),
            initiated_by="it-e2e-dirty",
        )
        dirty_gbm_id = _registry_id(serving, dirty_handle["run_id"], "hist_gradient_boosting")
        conn_deploy = psycopg.connect(
            **{
                **serving["conninfo"],
                "user": "role_deploy",
                "password": serving["role_passwords"]["role_deploy"],
            }
        )
        conn_deploy.autocommit = True
        with pytest.raises(psycopg.errors.RaiseException, match="deployment-ineligible"):
            conn_deploy.execute(
                "select forecast_output.promote_candidate(%s, 'it', 'it', now(), 1.0)",
                (dirty_gbm_id,),
            )
        conn_deploy.close()

        # a deployment-eligible (clean-tree) publication via the same publication
        # machinery, then the full serving chain: rebuild (still nothing active),
        # promotion, coordinated rebuild, registry-gated serving
        clean = _publish_run(serving, provenance=serving["clean_provenance"])
        serving["rebuild"]()
        assert _production_identity(serving) == set()  # no active model yet
        assert _served_run_ids(serving, "fct_forecast_monthly") == set()

        _promote(serving, _registry_id(serving, clean["run_id"], "hist_gradient_boosting"))
        serving["rebuild"]()
        assert _active_identity(admin) == (clean["run_id"], "hist_gradient_boosting")
        # production: exactly the promoted model of the promoted run
        assert _production_identity(serving) == {(clean["run_id"], "hist_gradient_boosting")}
        # comparative: every model of the active run, naive baseline included
        assert _served_run_ids(serving, "fct_forecast_monthly") == {clean["run_id"]}
        assert _comparative_models(serving) == {
            "seasonal_naive",
            "ridge_log1p",
            "hist_gradient_boosting",
        }
        # mutual consistency: production rows are the active model's source rows
        source_rows = admin.execute(
            "select count(*) from forecast_output.forecast_lines "
            "where run_id = %s and model_name = 'hist_gradient_boosting'",
            (clean["run_id"],),
        ).fetchone()[0]
        production_rows = admin.execute(
            "select count(*) from marts.fct_production_forecast_monthly"
        ).fetchone()[0]
        assert production_rows == source_rows
        admin.close()
