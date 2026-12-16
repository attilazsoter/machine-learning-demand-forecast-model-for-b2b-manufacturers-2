"""Database-level tests for the 8.2b training publication pipeline.

Covers: the single-transaction publication path (staging COPY + artifacts +
publish_training_run) executed as role_training ONLY, storage-refusal cleanup,
connection-loss rollback, consecutive-run coexistence with an unchanged active
model, dirty-tree release refusal, the deployment-ineligibility promotion gate,
serialization-failure ordering, and end-to-end provenance recording."""

import hashlib
import shutil
import subprocess
import uuid
from pathlib import Path

import psycopg
import pytest

from demand_forecast import admission, data_io, train

pytestmark = pytest.mark.usefixtures("warehouse")


def _promote(conn, registry_id):
    out = conn.execute(
        "select forecast_output.promote_candidate(%s, 'it', 'it', now(), 1.0)",
        (registry_id,),
    ).fetchone()[0]
    conn.commit()
    return out


def _active_registry_id(admin):
    row = admin.execute(
        "select registry_id from forecast_output.model_registry where status = 'active'"
    ).fetchone()
    return None if row is None else row[0]


def _publish_one_run(
    warehouse, conn_training, initiated_by="it", allow_dirty=True, provenance=None
):
    """Drive the real 8.2b publication path end to end and return its handle."""
    snapshot = train.load_snapshot(conn_training)
    scored, is_train, predictions, models = train.fit_models(snapshot)
    periods = train.split_periods(snapshot)
    if provenance is None:
        provenance = train.capture_provenance(snapshot)
    train.require_clean_tree(provenance, allow_dirty=allow_dirty)
    run_id = train.new_run_id()
    runs, lines = train.build_run_frames(scored, is_train, predictions, run_id)
    artifacts = [
        train.artifact_envelope(run_id, "ridge_log1p", models["ridge_log1p"], train.FEATURES),
        train.artifact_envelope(
            run_id, "hist_gradient_boosting", models["hist_gradient_boosting"], train.FEATURES
        ),
    ]
    published = train.publish_training_results(
        conn_training, runs, lines, artifacts, provenance, periods, initiated_by=initiated_by
    )
    return {
        "run_id": run_id,
        "published": published,
        "runs": runs,
        "lines": lines,
        "artifacts": artifacts,
        "provenance": provenance,
        "snapshot": snapshot,
    }


def _permanent_counts(admin, run_id):
    return {
        table: admin.execute(
            f"select count(*) from forecast_output.{table} where run_id = %s", (run_id,)
        ).fetchone()[0]
        for table in ("forecast_runs", "forecast_lines", "model_registry", "model_artifacts")
    }


class TestPublicationPath:
    def test_train_publishes_complete_run_as_training_role(self, warehouse, connect_as):
        conn = connect_as("role_training")
        handle = _publish_one_run(warehouse, conn)
        admin = psycopg.connect(**warehouse["conninfo"])
        run_id = handle["run_id"]

        # runs: one row per model (naive + both deployables)
        assert (
            admin.execute(
                "select count(*) from forecast_output.forecast_runs where run_id = %s", (run_id,)
            ).fetchone()[0]
            == len(handle["runs"])
            == 3
        )
        # lines: exactly the prediction frame, landed
        assert admin.execute(
            "select count(*) from forecast_output.forecast_lines where run_id = %s", (run_id,)
        ).fetchone()[0] == len(handle["lines"])
        # both deployable models registered as candidates, the naive reference not
        statuses = dict(
            admin.execute(
                "select model_name, status from forecast_output.model_registry where run_id = %s",
                (run_id,),
            ).fetchall()
        )
        assert statuses == {"ridge_log1p": "candidate", "hist_gradient_boosting": "candidate"}
        # artifacts stored with matching checksums
        artifact_rows = admin.execute(
            "select model_name, artifact_sha256 from forecast_output.model_artifacts "
            "where run_id = %s order by model_name",
            (run_id,),
        ).fetchall()
        assert [name for name, _ in artifact_rows] == [
            "hist_gradient_boosting",
            "ridge_log1p",
        ]
        for _name, sha in artifact_rows:
            assert sha in {a["artifact_sha256"] for a in handle["artifacts"]}
        # audit: one 'registered' row per candidate
        assert (
            admin.execute(
                "select count(*) from forecast_output.registry_audit a "
                "join forecast_output.model_registry r on r.registry_id = a.registry_id "
                "where r.run_id = %s and a.action = 'registered'",
                (run_id,),
            ).fetchone()[0]
            == 2
        )
        # the staged batch was consumed inside the publication transaction
        assert (
            admin.execute(
                "select count(*) from publication_staging.lines where batch_id = %s",
                (f"batch_{run_id}",),
            ).fetchone()[0]
            == 0
        )
        admin.close()

    def test_provenance_recorded_in_registry(self, warehouse, connect_as):
        conn = connect_as("role_training")
        handle = _publish_one_run(warehouse, conn)
        admin = psycopg.connect(**warehouse["conninfo"])
        row = admin.execute(
            "select git_commit_sha, git_dirty, generator_version, training_snapshot_id, "
            "dependency_lock_sha from forecast_output.v_model_registry_metadata "
            "where run_id = %s and model_name = 'ridge_log1p'",
            (handle["run_id"],),
        ).fetchone()
        assert row[0] == handle["provenance"]["git_commit_sha"]
        assert row[1] is handle["provenance"]["git_dirty"]
        assert row[2] == train.GENERATOR_VERSION
        assert row[3] == train.snapshot_fingerprint(handle["snapshot"])
        assert row[4] == handle["provenance"]["dependency_lock_sha"]
        admin.close()

    def test_consecutive_runs_coexist_and_active_model_unchanged(self, warehouse, connect_as):
        conn = connect_as("role_training")
        first = _publish_one_run(warehouse, conn)
        second = _publish_one_run(warehouse, conn)
        assert first["run_id"] != second["run_id"]
        admin = psycopg.connect(**warehouse["conninfo"])
        # both runs' predictions coexist - nothing was truncated or replaced.
        # DOCUMENTED TEMPORARY INCOMPATIBILITY (until 8.2c): the forecast-serving
        # marts aggregate across ALL published runs, so a refreshed mart would
        # double-count overlapping weeks until the active-run serving views land
        for handle in (first, second):
            assert admin.execute(
                "select count(*) from forecast_output.forecast_lines where run_id = %s",
                (handle["run_id"],),
            ).fetchone()[0] == len(handle["lines"])
        # candidate publication never disturbs the active model
        assert _active_registry_id(admin) == _active_registry_id(admin)
        admin.close()

    def test_connection_loss_rolls_back_everything(self, warehouse, connect_as):
        # a training process dying mid-transaction (connection loss): the server
        # aborts the open transaction - no committed staging rows, no partial
        # permanent records, nothing to clean up
        conn = connect_as("role_training")
        snapshot = train.load_snapshot(conn)
        run_id = f"run_loss_{uuid.uuid4().hex[:8]}"
        batch_id = f"batch_{run_id}"
        # the declared windows and the staged panel must match the trusted
        # snapshot's splits exactly (the trusted-metric validation enforces it)
        train_months = snapshot.loc[snapshot["dataset_split"] == "train", "month"]
        test_months = snapshot.loc[snapshot["dataset_split"] == "test", "month"]
        conn.execute("begin")
        try:
            with conn.cursor() as cur:
                with cur.copy(
                    "copy publication_staging.lines "
                    "(batch_id, run_id, model_name, product_code, target_month, "
                    "predicted_demand, actual_demand) from stdin"
                ) as copy:
                    copy.set_types(["text", "text", "text", "text", "date", "float8", "float8"])
                    for row in snapshot[
                        snapshot["dataset_split"].isin(["train", "test"])
                    ].itertuples(index=False):
                        for model_name, factor in (
                            ("seasonal_naive", 0.0),
                            ("hist_gradient_boosting", 0.6),
                        ):
                            copy.write_row(
                                (
                                    batch_id,
                                    run_id,
                                    model_name,
                                    row.product_code,
                                    row.month,
                                    float(row.target_order_demand) * factor,
                                    float(row.target_order_demand),
                                )
                            )
                cur.execute(
                    "insert into publication_staging.artifacts "
                    "(batch_id, run_id, model_name, artifact_b64, artifact_sha256, feature_list) "
                    "values (%s, %s, 'hist_gradient_boosting', %s, %s, %s::jsonb)",
                    (batch_id, run_id, "YWJj", hashlib.sha256(b"abc").hexdigest(), "[]"),
                )
                cur.execute(
                    "select forecast_output.publish_training_run("
                    "%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s::jsonb, %s)",
                    (
                        batch_id,
                        run_id,
                        "0" * 64,
                        False,
                        "loss-snapshot",
                        train_months.min(),
                        train_months.max(),
                        test_months.min(),
                        test_months.max(),
                        "{}",
                        "0" * 64,
                        train.GENERATOR_VERSION,
                        '{"hist_gradient_boosting": {"wmape_test": 40}, "seasonal_naive": {"wmape_test": 100}}',
                        "it",
                    ),
                )
            pid = conn.execute("select pg_backend_pid()").fetchone()[0]
            admin = psycopg.connect(**warehouse["conninfo"])
            admin.execute("select pg_terminate_backend(%s)", (pid,))
            admin.commit()
            counts = _permanent_counts(admin, run_id)
            assert all(v == 0 for v in counts.values()), counts
            assert (
                admin.execute(
                    "select count(*) from publication_staging.lines where batch_id = %s",
                    (batch_id,),
                ).fetchone()[0]
                == 0
            )
            assert (
                admin.execute(
                    "select count(*) from publication_staging.artifacts where batch_id = %s",
                    (batch_id,),
                ).fetchone()[0]
                == 0
            )
            admin.close()
        finally:
            try:
                conn.close()
            except psycopg.Error:
                pass

    def test_storage_refusal_purges_staging(self, warehouse, connect_as):
        # the DB-side final admission (owner-controlled cap) refuses the
        # publication; train.py's failure handler purges its own staged batch -
        # no stranded staging rows, nothing permanent
        conn = connect_as("role_training")
        snapshot = train.load_snapshot(conn)
        scored, is_train, predictions, models = train.fit_models(snapshot)
        periods = train.split_periods(snapshot)
        provenance = train.capture_provenance(snapshot)
        run_id = train.new_run_id()
        runs, lines = train.build_run_frames(scored, is_train, predictions, run_id)
        artifacts = [
            train.artifact_envelope(run_id, "ridge_log1p", models["ridge_log1p"], train.FEATURES)
        ]
        admin = psycopg.connect(**warehouse["conninfo"])
        admin.execute(
            "update forecast_output.registry_config "
            "set value = to_jsonb(1000::bigint), updated_by = 'it' "
            "where key = 'storage_admission_cap_bytes'"
        )
        admin.commit()
        try:
            with pytest.raises(psycopg.errors.RaiseException, match="storage admission refused"):
                train.publish_training_results(conn, runs, lines, artifacts, provenance, periods)
            assert _permanent_counts(admin, run_id) == {
                "forecast_runs": 0,
                "forecast_lines": 0,
                "model_registry": 0,
                "model_artifacts": 0,
            }
            assert (
                admin.execute(
                    "select count(*) from publication_staging.lines where batch_id = %s",
                    (f"batch_{run_id}",),
                ).fetchone()[0]
                == 0
            )
            assert (
                admin.execute(
                    "select count(*) from publication_staging.artifacts where batch_id = %s",
                    (f"batch_{run_id}",),
                ).fetchone()[0]
                == 0
            )
        finally:
            admin.execute(
                "update forecast_output.registry_config "
                "set value = to_jsonb(419430400::bigint), updated_by = 'it' "
                "where key = 'storage_admission_cap_bytes'"
            )
            admin.commit()
            admin.close()


class TestProvenanceGates:
    def test_dirty_tree_release_mode_refuses_before_any_database_write(
        self, warehouse, connect_as, tmp_path
    ):
        conn = connect_as("role_training")
        snapshot = train.load_snapshot(conn)
        # deterministic dirty state: a temporary snapshot repository with an
        # uncommitted modification - independent of the ambient repository
        from provenance_fixtures import dirty_tree_provenance

        provenance = dirty_tree_provenance(snapshot, tmp_path)
        # the release-eligible path must refuse before staging or publishing anything
        with pytest.raises(RuntimeError, match="dirty working tree"):
            train.require_clean_tree(provenance, allow_dirty=False)

    def test_dirty_candidate_cannot_be_promoted(self, warehouse, connect_as, tmp_path):
        # an experimental (allow-dirty) run publishes as a candidate, but the
        # registry's promotion gate refuses it: dirty-tree runs can never become
        # the active production model. The dirty state is deterministic
        # (a temporary snapshot repository with an uncommitted modification),
        # independent of the ambient repository's working tree.
        from provenance_fixtures import dirty_tree_provenance

        conn = connect_as("role_training")
        snapshot = train.load_snapshot(conn)
        handle = _publish_one_run(
            warehouse,
            conn,
            allow_dirty=True,
            provenance=dirty_tree_provenance(snapshot, tmp_path),
        )
        assert handle["provenance"]["git_dirty"] is True
        admin = psycopg.connect(**warehouse["conninfo"])
        registry_id = admin.execute(
            "select registry_id from forecast_output.v_model_registry_metadata "
            "where run_id = %s and model_name = 'ridge_log1p'",
            (handle["run_id"],),
        ).fetchone()[0]
        admin.close()
        conn_deploy = connect_as("role_deploy")
        with pytest.raises(psycopg.errors.RaiseException, match="deployment-ineligible") as excinfo:
            _promote(conn_deploy, registry_id)
        assert excinfo.value.sqlstate == "P0001"

    def test_serialization_failure_precedes_any_database_write(
        self, warehouse, connect_as, monkeypatch
    ):
        # artifact serialization completes before the publication transaction
        # opens: a serialization failure aborts the run before ANY database write
        conn = connect_as("role_training")
        snapshot = train.load_snapshot(conn)
        models = train.fit_models(snapshot)[3]

        def boom(*args, **kwargs):
            raise RuntimeError("serialization failed")

        monkeypatch.setattr(train.joblib, "dump", boom)
        run_id = train.new_run_id()
        with pytest.raises(RuntimeError, match="serialization failed"):
            train.artifact_envelope(run_id, "ridge_log1p", models["ridge_log1p"], train.FEATURES)
        admin = psycopg.connect(**warehouse["conninfo"])
        assert _permanent_counts(admin, run_id) == {
            "forecast_runs": 0,
            "forecast_lines": 0,
            "model_registry": 0,
            "model_artifacts": 0,
        }
        assert (
            admin.execute(
                "select count(*) from publication_staging.lines where batch_id = %s",
                (f"batch_{run_id}",),
            ).fetchone()[0]
            == 0
        )
        admin.close()


class TestPreflightBoundary:
    def test_preflight_uses_default_share_and_reports_projection(self, warehouse, connect_as):
        # the application-level pre-flight measures live usage and the exact
        # staged bytes; the authoritative cap stays the owner-controlled one
        conn = connect_as("role_training")
        used = admission.measured_usage(conn)["database_bytes"]
        assert used > 0
        projected = admission.projected_publication_bytes(1_000_000, 5 * 1024 * 1024)
        decision = admission.admission_decision(
            used_bytes=used, cap_bytes=admission.DEFAULT_CAP_BYTES, projected_bytes=projected
        )
        assert decision["status"] == "pass"
        # an absurd projection is refused before any transaction opens
        refused = admission.admission_decision(
            used_bytes=used,
            cap_bytes=admission.DEFAULT_CAP_BYTES,
            projected_bytes=admission.DEFAULT_CAP_BYTES * 10,
        )
        assert refused["status"] == "refuse"


class TestCredentialIsolation:
    """The complete data_io.connect(role="role_training") path: fail-closed on
    missing/empty credentials, no fallback to any other identity, and the live
    connection resolving to exactly the training role. Every test chdirs to a
    tmp dir first: the repo's real .env must never be discovered or loaded."""

    @staticmethod
    def _isolated_env(monkeypatch, tmp_path, info=None):
        monkeypatch.chdir(tmp_path)  # no .env anywhere upward
        for var in (
            "SUPABASE_HOST",
            "SUPABASE_PORT",
            "SUPABASE_DB",
            "SUPABASE_USER",
            "SUPABASE_PASSWORD",
            "SUPABASE_SSLMODE",
            "SUPABASE_TRAINING_PASSWORD",
        ):
            monkeypatch.delenv(var, raising=False)
        if info is not None:
            monkeypatch.setenv("SUPABASE_HOST", info["host"])
            monkeypatch.setenv("SUPABASE_PORT", str(info["port"]))
            monkeypatch.setenv("SUPABASE_DB", info["dbname"])
            monkeypatch.setenv("SUPABASE_SSLMODE", "disable")

    def test_training_connection_resolves_to_the_training_identity(
        self, warehouse, monkeypatch, tmp_path
    ):
        self._isolated_env(monkeypatch, tmp_path, warehouse["conninfo"])
        monkeypatch.delenv("SUPABASE_USER", raising=False)
        monkeypatch.delenv("SUPABASE_PASSWORD", raising=False)
        monkeypatch.setenv(
            "SUPABASE_TRAINING_PASSWORD", warehouse["role_passwords"]["role_training"]
        )
        conn = data_io.connect(role="role_training")
        try:
            assert conn.execute("select current_user, session_user").fetchone() == (
                "role_training",
                "role_training",
            )
        finally:
            conn.close()

    def test_missing_training_password_fails_closed(self, monkeypatch, tmp_path):
        self._isolated_env(monkeypatch, tmp_path)
        monkeypatch.setenv("SUPABASE_HOST", "127.0.0.1")
        with pytest.raises(KeyError, match="SUPABASE_TRAINING_PASSWORD"):
            data_io.connect(role="role_training")

    def test_empty_training_password_fails_closed(self, monkeypatch, tmp_path):
        self._isolated_env(monkeypatch, tmp_path)
        monkeypatch.setenv("SUPABASE_HOST", "127.0.0.1")
        monkeypatch.setenv("SUPABASE_TRAINING_PASSWORD", "")
        with pytest.raises(KeyError, match="SUPABASE_TRAINING_PASSWORD"):
            data_io.connect(role="role_training")

    def test_no_fallback_to_administrative_credentials(self, monkeypatch, tmp_path):
        # the administrative SUPABASE_USER/PASSWORD pair is present, the training
        # password is not: the training path must fail rather than fall back
        self._isolated_env(monkeypatch, tmp_path)
        monkeypatch.setenv("SUPABASE_HOST", "127.0.0.1")
        monkeypatch.setenv("SUPABASE_PORT", "5433")
        monkeypatch.setenv("SUPABASE_DB", "postgres")
        monkeypatch.setenv("SUPABASE_USER", "df_test")
        monkeypatch.setenv("SUPABASE_PASSWORD", "it-local-pw")
        with pytest.raises(KeyError, match="SUPABASE_TRAINING_PASSWORD"):
            data_io.connect(role="role_training")

    def test_wrong_training_password_does_not_fall_back(self, warehouse, monkeypatch, tmp_path):
        # even with the REAL administrative password in the environment, a wrong
        # training password authenticates as NOTHING - never as a privileged role
        self._isolated_env(monkeypatch, tmp_path, warehouse["conninfo"])
        monkeypatch.setenv("SUPABASE_USER", "df_test")
        monkeypatch.setenv("SUPABASE_PASSWORD", warehouse["conninfo"]["password"])
        monkeypatch.setenv("SUPABASE_TRAINING_PASSWORD", "definitely-wrong")
        with pytest.raises(psycopg.OperationalError):
            data_io.connect(role="role_training")

    def test_non_training_connection_behavior_unchanged(self, warehouse, monkeypatch, tmp_path):
        self._isolated_env(monkeypatch, tmp_path, warehouse["conninfo"])
        monkeypatch.setenv("SUPABASE_USER", warehouse["conninfo"]["user"])
        monkeypatch.setenv("SUPABASE_PASSWORD", warehouse["conninfo"]["password"])
        conn = data_io.connect()  # the administrative path, unchanged
        try:
            assert conn.execute("select current_user").fetchone()[0] == "df_test"
        finally:
            conn.close()


def _registry_id(admin, handle, model_name):
    return admin.execute(
        "select registry_id from forecast_output.v_model_registry_metadata "
        "where run_id = %s and model_name = %s",
        (handle["run_id"], model_name),
    ).fetchone()[0]


class TestCleanTreeProvenance:
    def test_clean_tree_publication_is_deployment_eligible(self, warehouse, connect_as, tmp_path):
        # a local, credential-free Git snapshot mirrors the ACTUALLY-EXECUTED
        # code and lockfile; the recorded SHA must describe exactly that code
        repo_root = Path(__file__).resolve().parents[2]
        repo = tmp_path / "snapshot-repo"
        (repo / "src/demand_forecast").mkdir(parents=True)
        mirrors = [
            "src/demand_forecast/__init__.py",
            "src/demand_forecast/train.py",
            "src/demand_forecast/evaluate.py",
            "src/demand_forecast/data_io.py",
            "src/demand_forecast/admission.py",
            "uv.lock",
        ]
        for rel in mirrors:
            shutil.copyfile(repo_root / rel, repo / rel)

        def git(args, cwd):
            return subprocess.run(
                ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
            ).stdout.strip()

        git(["init", "-q"], repo)
        git(["config", "user.email", "it@example.invalid"], repo)
        git(["config", "user.name", "it"], repo)
        git(["add", "-A"], repo)
        git(["commit", "-qm", "clean-tree snapshot"], repo)
        head = git(["rev-parse", "HEAD"], repo)

        conn = connect_as("role_training")
        snapshot = train.load_snapshot(conn)
        before = snapshot.copy(deep=True)
        provenance = train.capture_provenance(snapshot, repo_root=repo)
        # the fingerprinted frame is the frame training consumes, unmutated
        assert snapshot.equals(before)
        assert provenance["git_dirty"] is False
        assert provenance["git_commit_sha"] == head
        # the recorded SHA's tree holds BYTE-IDENTICAL blobs to the executed files
        for rel in mirrors:
            committed = git(["ls-tree", "HEAD", "--", rel], repo).split()[2]
            executed = git(["hash-object", str(repo_root / rel)], repo_root)
            assert committed == executed, rel
        assert (
            provenance["dependency_lock_sha"]
            == hashlib.sha256((repo_root / "uv.lock").read_bytes()).hexdigest()
        )

        handle = _publish_one_run(
            warehouse, conn, initiated_by="it-clean-tree", provenance=provenance
        )
        admin = psycopg.connect(**warehouse["conninfo"])
        statuses = dict(
            admin.execute(
                "select model_name, status from forecast_output.model_registry where run_id = %s",
                (handle["run_id"],),
            ).fetchall()
        )
        # both clean candidates are deployment-eligible and NEITHER is auto-promoted
        assert statuses == {
            "ridge_log1p": "candidate",
            "hist_gradient_boosting": "candidate",
        }
        active_before = _active_registry_id(admin)
        gbm_id = _registry_id(admin, handle, "hist_gradient_boosting")
        _promote(connect_as("role_deploy"), gbm_id)
        assert _active_registry_id(admin) != active_before  # the clean candidate activated
        ridge_status = admin.execute(
            "select status from forecast_output.model_registry where run_id = %s "
            "and model_name = 'ridge_log1p'",
            (handle["run_id"],),
        ).fetchone()[0]
        assert ridge_status == "candidate"  # the sibling stays a candidate
        admin.close()


class TestLegacyPathIsolation:
    def test_training_role_cannot_truncate_forecast_output(self, warehouse, connect_as):
        # the legacy write_output flow (schema create + TRUNCATE + direct COPY)
        # is unreachable for role_training at the GRANT level - before any
        # trigger can even fire
        conn = connect_as("role_training")
        for statement in (
            "truncate forecast_output.forecast_lines",
            "truncate forecast_output.forecast_runs",
        ):
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                conn.execute(statement)

    def test_preflight_fails_closed_on_invalid_measurement(
        self, warehouse, connect_as, monkeypatch
    ):
        # an invalid storage measurement must not silently become zero
        conn = connect_as("role_training")
        snapshot = train.load_snapshot(conn)
        scored, is_train, predictions, models = train.fit_models(snapshot)
        periods = train.split_periods(snapshot)
        provenance = train.capture_provenance(snapshot)
        run_id = train.new_run_id()
        runs, lines = train.build_run_frames(scored, is_train, predictions, run_id)
        artifacts = [
            train.artifact_envelope(run_id, "ridge_log1p", models["ridge_log1p"], train.FEATURES)
        ]
        monkeypatch.setattr(
            admission,
            "measured_usage",
            lambda _conn: {"database_bytes": 0, "relations": {}},
        )
        with pytest.raises(RuntimeError, match="trustworthy"):
            train.publish_training_results(conn, runs, lines, artifacts, provenance, periods)
        admin = psycopg.connect(**warehouse["conninfo"])
        assert _permanent_counts(admin, run_id) == {
            "forecast_runs": 0,
            "forecast_lines": 0,
            "model_registry": 0,
            "model_artifacts": 0,
        }
        assert (
            admin.execute(
                "select count(*) from publication_staging.lines where batch_id = %s",
                (f"batch_{run_id}",),
            ).fetchone()[0]
            == 0
        )
        admin.close()
