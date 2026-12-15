"""Step 8.2d: one consolidated end-to-end scenario over the REAL pipeline.

train.main() - the actual entry point - runs over the actual training-role
connection path (data_io.connect(role="role_training") with synthetic
credentials against the disposable serving database). Administrative access is
used only for fixture provisioning and independent verification assertions.
Verifies the mutual consistency of publication, candidate registration,
artifacts, provenance, audit records and the Power BI-facing marts, and that
candidate publication neither promotes a model nor changes the active model."""

import hashlib

import pytest
from test_serving_latest_run_db import _admin, _mart_count, _served_run_ids

from demand_forecast import train

pytestmark = pytest.mark.usefixtures("serving_warehouse")


def _active_registry_id(admin):
    row = admin.execute(
        "select registry_id from forecast_output.model_registry where status = 'active'"
    ).fetchone()
    return None if row is None else row[0]


class TestConsolidatedEndToEnd:
    def test_real_entry_point_publishes_and_serves(self, serving_warehouse, monkeypatch, tmp_path):
        serving = serving_warehouse
        info = serving["conninfo"]
        # isolated env: the repo's real .env must never be discovered or loaded
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("SUPABASE_HOST", info["host"])
        monkeypatch.setenv("SUPABASE_PORT", str(info["port"]))
        monkeypatch.setenv("SUPABASE_DB", info["dbname"])
        monkeypatch.setenv("SUPABASE_SSLMODE", "disable")
        monkeypatch.setenv("SUPABASE_TRAINING_PASSWORD", serving["role_passwords"]["role_training"])

        admin = _admin(serving)
        active_before = _active_registry_id(admin)
        staging_before = admin.execute("select count(*) from publication_staging.lines").fetchone()[
            0
        ]
        admin.close()

        # the REAL entry point over the REAL training-role connection path
        assert train.main(["--allow-dirty"]) == 0

        admin = _admin(serving)
        run_id, _trained_at = admin.execute(
            "select run_id, max(trained_at) from forecast_output.forecast_runs "
            "group by run_id order by max(trained_at) desc limit 1"
        ).fetchone()

        # publication: three model rows, two deployable candidates, naive unregistered
        runs = admin.execute(
            "select model_name from forecast_output.forecast_runs where run_id = %s",
            (run_id,),
        ).fetchall()
        assert {name for (name,) in runs} == {
            "seasonal_naive",
            "ridge_log1p",
            "hist_gradient_boosting",
        }
        statuses = dict(
            admin.execute(
                "select model_name, status from forecast_output.model_registry where run_id = %s",
                (run_id,),
            ).fetchall()
        )
        assert statuses == {
            "ridge_log1p": "candidate",
            "hist_gradient_boosting": "candidate",
        }

        # provenance recorded on the registry card
        git_dirty, generator_version, dependency_lock_sha = admin.execute(
            "select git_dirty, generator_version, dependency_lock_sha "
            "from forecast_output.v_model_registry_metadata "
            "where run_id = %s and model_name = 'ridge_log1p'",
            (run_id,),
        ).fetchone()
        assert git_dirty is True  # the development tree is dirty during Step 8.2
        assert generator_version == train.GENERATOR_VERSION
        assert (
            dependency_lock_sha
            == hashlib.sha256((train._REPO_ROOT / "uv.lock").read_bytes()).hexdigest()
        )

        # artifacts internally consistent: stored checksum == sha256(stored bytes)
        consistent = admin.execute(
            "select count(*) from forecast_output.model_artifacts "
            "where run_id = %s and artifact_sha256 = encode(sha256(artifact), 'hex')",
            (run_id,),
        ).fetchone()[0]
        assert consistent == 2

        # audit: one 'registered' record per candidate
        assert (
            admin.execute(
                "select count(*) from forecast_output.registry_audit a "
                "join forecast_output.model_registry r on r.registry_id = a.registry_id "
                "where r.run_id = %s and a.action = 'registered'",
                (run_id,),
            ).fetchone()[0]
            == 2
        )

        # the staging loading dock was fully consumed inside the publication
        assert (
            admin.execute("select count(*) from publication_staging.lines").fetchone()[0]
            == staging_before
        )

        # candidate publication neither promoted nor changed the active model
        assert _active_registry_id(admin) == active_before

        # coordinated rebuild: the marts serve exactly this run
        serving["rebuild"]()
        assert _served_run_ids(serving, "fct_forecast_monthly") == {run_id}
        assert _served_run_ids(serving, "fct_forecast_accuracy_monthly") == {run_id}

        # mutual consistency: mart rows == source rows for the served run
        source_rows = admin.execute(
            "select count(*) from forecast_output.forecast_lines where run_id = %s",
            (run_id,),
        ).fetchone()[0]
        assert _mart_count(serving, "fct_forecast_monthly") == source_rows

        # the naive baseline comparison is intact within the served run
        served_models = {
            r[0]
            for r in admin.execute(
                "select distinct model_name from marts.fct_forecast_monthly"
            ).fetchall()
        }
        assert served_models == {
            "seasonal_naive",
            "ridge_log1p",
            "hist_gradient_boosting",
        }
        admin.close()
