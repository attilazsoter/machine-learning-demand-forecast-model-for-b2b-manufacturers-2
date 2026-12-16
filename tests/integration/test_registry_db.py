"""Database-level tests for the Phase 8 model registry + atomic publication.

Covers: role-scoped permissions (positive + negative), the atomic publication
flow (staging -> one-transaction move -> registrations -> artifacts -> audit ->
staging cleanup), prediction immutability for registered runs, champion-
challenger and naive gates, population equality, serialization, transactional
rollback, TRUNCATE safeguards and read scopes.

Requires TEST_POSTGRES_URL (ephemeral Postgres) - skips otherwise."""

import base64
import hashlib
import io
import json
import os
import uuid

import joblib
import psycopg
import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("TEST_POSTGRES_URL"),
    reason="set TEST_POSTGRES_URL to run integration tests (ephemeral Postgres)",
)


def _suffix() -> str:
    return uuid.uuid4().hex[:8]


_PUBLISH_SQL = """
select forecast_output.publish_training_run(
    %s, %s, %s, false, %s,
    date '2012-02-01', date '2015-12-31',
    date '2016-01-01', date '2016-06-30',
    '{}'::jsonb, 'fixture-lock-sha', 'simulate@42', %s::jsonb, 'it-initiator')
"""


def _stage_batch(conn_training, run_id, naive_wmape, gbm_wmape, extra_models=None, commit=True):
    """Stage a synthetic run's prediction lines + artifacts (the loading dock).

    Stages the FULL trusted snapshot panel (train + test), exactly like the real
    training pipeline: the trusted-metric validation refuses partial panels.
    The training role may stage freely; publication is a separate, atomic step.
    Returns the batch handle the publication consumes."""
    buf = io.BytesIO()
    joblib.dump({"kind": "test-artifact", "run_id": run_id}, buf)
    artifact_bytes = buf.getvalue()
    artifact_sha = hashlib.sha256(artifact_bytes).hexdigest()
    artifact_b64 = base64.b64encode(artifact_bytes).decode()
    batch_id = f"batch_{run_id}"
    feature_list = [
        "ref_seasonal_demand_avg",
        "order_backlog_units",
        "channel_inventory_units",
        "high_season",
        "demand_lag_1m",
        "demand_lag_2m",
    ]
    # Step 8.3: the declared metrics must equal the database's recomputation from
    # the staged lines - the synthetic predictions are FACTOR-DERIVED so each
    # model's test-window WMAPE is exactly its declared value
    # (predicted = (1 - wmape/100) x actual  =>  WMAPE == wmape). The naive
    # baseline is staged and validated exactly as rigorously as the candidates.
    staged_models = [("seasonal_naive", naive_wmape), ("hist_gradient_boosting", gbm_wmape)] + [
        (name, wmape) for name, wmape in (extra_models or [])
    ]

    staged_lines = 0
    with conn_training.cursor() as cur:
        for model_name, wmape in staged_models:
            factor = 1.0 - float(wmape) / 100.0
            cur.execute(
                """
                insert into publication_staging.lines
                    (batch_id, run_id, model_name, product_code, target_month,
                     predicted_demand, actual_demand)
                select %s, %s, %s, product_code, month,
                       target_order_demand * %s, target_order_demand
                from marts.fct_feature_snapshot_monthly
                where dataset_split in ('train', 'test')
                """,
                (batch_id, run_id, model_name, factor),
            )
            staged_lines += cur.rowcount
        for model_name, _wmape in staged_models:
            if model_name == "seasonal_naive":
                continue  # the naive reference is never registered or artifact-stored
            cur.execute(
                """
                insert into publication_staging.artifacts
                    (batch_id, run_id, model_name, artifact_b64, artifact_sha256, feature_list)
                values (%s, %s, %s, %s, %s, %s::jsonb)
                """,
                (
                    batch_id,
                    run_id,
                    model_name,
                    artifact_b64,
                    artifact_sha,
                    json.dumps(feature_list),
                ),
            )
    if commit:
        conn_training.commit()
    metrics = json.dumps(
        {
            "seasonal_naive": {"wmape_test": float(naive_wmape)},
            **{
                name: {
                    "wmape_test": float(wmape),
                    "fva": float(naive_wmape) - float(wmape),
                }
                for name, wmape in staged_models
                if name != "seasonal_naive"
            },
        }
    )
    return {
        "batch_id": batch_id,
        "run_id": run_id,
        "metrics": metrics,
        "artifact_sha": artifact_sha,
        "staged_lines": staged_lines,
        "staged_artifacts": sum(1 for name, _w in staged_models if name != "seasonal_naive"),
    }


def _publish_batch(conn_training, batch):
    """Invoke the atomic publication as role_training - the TRAINING capability.

    The training pipeline must never need deployment credentials: staging plus
    EXECUTE on publish_training_run is the entire publication surface."""
    conn_training.execute(
        _PUBLISH_SQL,
        (
            batch["batch_id"],
            batch["run_id"],
            "0" * 64,
            "fixture-snapshot-id",
            batch["metrics"],
        ),
    )
    return batch


def _publish_run(warehouse, conn_training, run_id, naive_wmape, gbm_wmape, extra_models=None):
    """Stage a synthetic run and atomically publish it as role_training.

    Returns {"run_id", "registry_ids", "artifact_sha"}: the registry ids of the
    deployable models created by the publication (the naive reference is published
    but never registered). The registry-id lookup is a harness VERIFICATION read
    over the admin connection - it is not part of the publication path."""
    batch = _stage_batch(conn_training, run_id, naive_wmape, gbm_wmape, extra_models)
    _publish_batch(conn_training, batch)
    admin = psycopg.connect(**warehouse["conninfo"])
    registry_ids = dict(
        admin.execute(
            "select model_name, registry_id from forecast_output.v_model_registry_metadata "
            "where run_id = %s",
            (run_id,),
        ).fetchall()
    )
    admin.close()
    return {"run_id": run_id, "registry_ids": registry_ids, "artifact_sha": batch["artifact_sha"]}


def _active_registry_id(conn) -> int:
    return conn.execute(
        "select registry_id from forecast_output.v_model_registry_metadata where status = 'active'"
    ).fetchone()[0]


def _promote(
    conn_as_deploy,
    registry_id: int,
    initiated_by="it-initiator",
    approved_by="it-approver",
    min_improvement="1.0",
):
    result = conn_as_deploy.execute(
        "select forecast_output.promote_candidate(%s, %s, %s, now(), %s)",
        (registry_id, initiated_by, approved_by, min_improvement),
    ).fetchone()[0]
    conn_as_deploy.commit()
    return result


def _rollback(
    conn_as_deploy, registry_id: int, initiated_by="it-initiator", approved_by="it-approver"
):
    result = conn_as_deploy.execute(
        "select forecast_output.rollback_model(%s, %s, %s, now())",
        (registry_id, initiated_by, approved_by),
    ).fetchone()[0]
    conn_as_deploy.commit()
    return result


@pytest.fixture(scope="session")
def champion(warehouse, connect_as):
    """Register + promote a synthetic champion: naive 100%, candidate 50%."""
    conn_training = connect_as("role_training")
    run_id = f"it_run_champion_{_suffix()}"
    published = _publish_run(
        warehouse,
        conn_training,
        run_id,
        "100",
        "50",
    )
    conn_deploy = connect_as("role_deploy")
    _promote(conn_deploy, published["registry_ids"]["hist_gradient_boosting"])
    return {
        "run_id": run_id,
        "registry_id": published["registry_ids"]["hist_gradient_boosting"],
        "wmape": 50.0,
    }


class TestPermissions:
    def test_training_cannot_insert_published_predictions_directly(self, warehouse, connect_as):
        # the atomic publication replaced direct inserts: role_training has no
        # INSERT on the permanent prediction tables at all
        conn = connect_as("role_training")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute(
                "insert into forecast_output.forecast_lines "
                "(run_id, model_name, product_code, target_month, predicted_demand, actual_demand) "
                "values ('x', 'hist_gradient_boosting', 'Product_A', date '2016-01-01', 1, 1)"
            )

    def test_training_cannot_register_candidates_directly(self, warehouse, connect_as):
        # register_candidate is the bootstrap/legacy path: EXECUTE was revoked from
        # role_training when the atomic publication replaced it
        conn = connect_as("role_training")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute(
                "select forecast_output.register_candidate(%s, 'hist_gradient_boosting', "
                "'x', 's', date '2012-02-01', date '2015-12-31', "
                "date '2016-01-01', date '2016-06-30', '{}'::jsonb, 'sha', 1, 2, 'it')",
                (f"it_run_denied_{_suffix()}",),
            )

    def test_deploy_cannot_register_candidates_directly(self, warehouse, connect_as):
        # candidates enter the registry exclusively through the atomic publication:
        # deployment cannot bypass it via standalone registration either - the
        # legacy path is registry-owner-only (stage-II live migration)
        conn = connect_as("role_deploy")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute(
                "select forecast_output.register_candidate(%s, 'hist_gradient_boosting', "
                "'x', 's', date '2012-02-01', date '2015-12-31', "
                "date '2016-01-01', date '2016-06-30', '{}'::jsonb, 'sha', 1, 2, 'it')",
                (f"it_run_deploy_{_suffix()}",),
            )

    def test_training_cannot_promote(self, warehouse, connect_as):
        conn = connect_as("role_training")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("select forecast_output.promote_candidate(1, 'x', 'y')")

    def test_deploy_cannot_update_registry_directly(self, warehouse, connect_as, champion):
        conn = connect_as("role_deploy")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute(
                "update forecast_output.model_registry set status = 'retired' "
                "where status = 'active'"
            )

    def test_training_cannot_modify_published_predictions(self, warehouse, connect_as, champion):
        conn = connect_as("role_training")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute(
                "update forecast_output.forecast_lines set predicted_demand = 1 where run_id = %s",
                (champion["run_id"],),
            )
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute(
                "delete from forecast_output.forecast_lines where run_id = %s",
                (champion["run_id"],),
            )

    def test_supabase_api_roles_have_no_table_access(self, warehouse):
        conn = psycopg.connect(**warehouse["conninfo"])
        for api_role in ("anon", "authenticated", "service_role"):
            if conn.execute("select 1 from pg_roles where rolname = %s", (api_role,)).fetchone():
                for table in ("model_registry", "forecast_lines", "forecast_runs"):
                    assert not conn.execute(
                        "select has_table_privilege(%s, %s, 'SELECT')",
                        (api_role, f"forecast_output.{table}"),
                    ).fetchone()[0]

    def test_public_has_no_function_execute(self, warehouse):
        conn = psycopg.connect(**warehouse["conninfo"])
        assert not conn.execute(
            "select has_function_privilege('public', "
            "'forecast_output.promote_candidate(bigint,text,text,timestamptz,numeric)', 'EXECUTE')"
        ).fetchone()[0]

    def test_publication_and_registration_execute_matrix(self, warehouse):
        # role separation: publication is a TRAINING capability (staging + EXECUTE
        # on publish_training_run is the whole publication surface - the 8.2b
        # pipeline needs no deployment credentials); standalone registration is
        # registry-owner-only (stage-II live migration); promotion/rollback/
        # rejection are deployment-only
        admin = psycopg.connect(**warehouse["conninfo"])
        publish_sig = (
            "forecast_output.publish_training_run(text,text,text,boolean,text,"
            "date,date,date,date,jsonb,text,text,jsonb,text)"
        )
        register_sig = (
            "forecast_output.register_candidate(text,text,text,text,date,date,"
            "date,date,jsonb,text,numeric,numeric,text)"
        )
        promote_sig = "forecast_output.promote_candidate(bigint,text,text,timestamptz,numeric)"
        # registry_owner appears in every row: owning a function implies EXECUTE,
        # so the definer path stays intact while no operational role can publish,
        # register standalone, or promote
        expected = {
            publish_sig: {"role_training", "registry_owner"},
            register_sig: {"registry_owner"},
            promote_sig: {"role_deploy", "registry_owner"},
        }
        for sig, granted in expected.items():
            for role in (
                "role_training",
                "role_deploy",
                "role_monitor",
                "role_reporting",
                "public",
                "registry_owner",
            ):
                has = admin.execute(
                    "select has_function_privilege(%s, %s, 'EXECUTE')", (role, sig)
                ).fetchone()[0]
                assert has == (role in granted), f"{sig} / {role}: EXECUTE={has}"

    def test_deploy_cannot_publish(self, warehouse, connect_as):
        # negative: deployment must not be able to publish training results
        conn = connect_as("role_deploy")
        with pytest.raises(psycopg.errors.InsufficientPrivilege, match="permission denied"):
            conn.execute(
                _PUBLISH_SQL,
                ("batch_deploy", f"it_run_deploy_{_suffix()}", "0" * 64, "s", "{}"),
            )

    def test_registry_functions_are_hardened_security_definer(self, warehouse):
        # every registry function is SECURITY DEFINER with a pinned search_path:
        # pg_catalog FIRST (no operator/type shadowing) and pg_temp LAST (no
        # temp-object hijack of unqualified references)
        admin = psycopg.connect(**warehouse["conninfo"])
        rows = admin.execute(
            "select p.proname, p.prosecdef, p.proconfig, pg_get_userbyid(p.proowner) "
            "from pg_proc p join pg_namespace n on n.oid = p.pronamespace "
            "where n.nspname = 'forecast_output' and p.proname in ("
            "'publish_training_run', 'register_candidate', 'promote_candidate', "
            "'rollback_model', 'reject_candidate', 'forbid_registered_run_mutation', "
            "'forbid_audit_mutation', 'forbid_registered_truncate', 'forbid_audit_truncate')"
        ).fetchall()
        assert {name for name, *_ in rows} == {
            "publish_training_run",
            "register_candidate",
            "promote_candidate",
            "rollback_model",
            "reject_candidate",
            "forbid_registered_run_mutation",
            "forbid_audit_mutation",
            "forbid_registered_truncate",
            "forbid_audit_truncate",
        }
        for name, prosecdef, proconfig, owner in rows:
            assert prosecdef, f"{name} is not SECURITY DEFINER"
            assert owner == "registry_owner", f"{name} owned by {owner}"
            search_path_entries = [e for e in (proconfig or []) if e.startswith("search_path=")]
            assert search_path_entries, f"{name} has no pinned search_path"
            parts = search_path_entries[0].split("=", 1)[1].split(", ")
            assert parts[0] == "pg_catalog", name
            assert parts[-1] == "pg_temp", name

    def test_untrusted_roles_cannot_create_in_trusted_schemas(self, warehouse, connect_as):
        # the trusted schemas referenced by the SECURITY DEFINER search paths must
        # not be creatable-in by any operational role, and not by PUBLIC either
        for role in ("role_training", "role_deploy", "role_monitor", "role_reporting"):
            conn = connect_as(role)
            for schema in ("forecast_output", "publication_staging"):
                with pytest.raises(psycopg.errors.InsufficientPrivilege):
                    conn.execute(f"create table {schema}.it_hack (id int)")
                with pytest.raises(psycopg.errors.InsufficientPrivilege):
                    conn.execute(
                        f"create function {schema}.it_hack() returns void "
                        "as 'select 1' language sql"
                    )
        admin = psycopg.connect(**warehouse["conninfo"])
        for schema in ("forecast_output", "publication_staging"):
            assert not admin.execute(
                "select has_schema_privilege('public', %s, 'CREATE')", (schema,)
            ).fetchone()[0], schema
        admin.close()

    def test_registry_config_is_owner_only(self, warehouse, connect_as):
        # the storage-admission configuration: no operational role may read or
        # modify it - the cap is changed administratively only
        for role in ("role_training", "role_deploy"):
            conn = connect_as(role)
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                conn.execute("select key, value from forecast_output.registry_config")
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                conn.execute(
                    "update forecast_output.registry_config "
                    "set value = to_jsonb(999999999999::bigint)"
                )


class TestPublication:
    def test_publish_registers_deployable_models_with_artifacts(self, warehouse, connect_as):
        conn_training = connect_as("role_training")
        run_id = f"it_run_pub_{_suffix()}"
        published = _publish_run(
            warehouse,
            conn_training,
            run_id,
            "100",
            "50",
            extra_models=[("ridge_log1p", "55")],
        )
        admin = psycopg.connect(**warehouse["conninfo"])
        runs = admin.execute(
            "select model_name, wmape_test from forecast_output.forecast_runs "
            "where run_id = %s order by model_name",
            (run_id,),
        ).fetchall()
        assert dict(runs) == {
            "hist_gradient_boosting": 50.0,
            "ridge_log1p": 55.0,
            "seasonal_naive": 100.0,
        }
        registry_rows = admin.execute(
            "select model_name, status from forecast_output.model_registry "
            "where run_id = %s order by model_name",
            (run_id,),
        ).fetchall()
        assert registry_rows == [
            ("hist_gradient_boosting", "candidate"),
            ("ridge_log1p", "candidate"),
        ]
        artifacts = admin.execute(
            "select model_name, artifact_sha256 from forecast_output.model_artifacts "
            "where run_id = %s order by model_name",
            (run_id,),
        ).fetchall()
        assert [name for name, _ in artifacts] == [
            "hist_gradient_boosting",
            "ridge_log1p",
        ]
        for _, sha in artifacts:
            assert sha == published["artifact_sha"]
        # the staged batch was cleared inside the publication transaction
        staging_rows = admin.execute(
            "select count(*) from publication_staging.lines where run_id = %s",
            (run_id,),
        ).fetchone()[0]
        assert staging_rows == 0

    def test_publish_refuses_empty_staging_batch(self, warehouse, connect_as):
        # the publication is invoked by role_training - the training capability
        batch_id = f"batch_empty_{_suffix()}"
        conn_training = connect_as("role_training")
        with pytest.raises(psycopg.errors.RaiseException) as excinfo:
            conn_training.execute(
                "select forecast_output.publish_training_run(%s, %s, %s, false, %s, "
                "date '2012-02-01', date '2015-12-31', date '2016-01-01', date '2016-06-30', "
                "'{}'::jsonb, 'sha', 'v', '{}'::jsonb, 'it')",
                (batch_id, f"it_run_empty_{_suffix()}", "0" * 64, "fixture-snapshot-id"),
            )
        assert excinfo.value.sqlstate == "P0001"  # RAISE EXCEPTION
        assert "empty or missing" in str(excinfo.value)

    def test_publish_refuses_duplicate_run(self, warehouse, connect_as):
        conn_training = connect_as("role_training")
        run_id = f"it_run_dup_{_suffix()}"
        _publish_run(
            warehouse,
            conn_training,
            run_id,
            "100",
            "50",
        )
        # publishing the same run_id again is refused (publications are unique)
        with pytest.raises(psycopg.errors.RaiseException, match="already published"):
            _publish_run(
                warehouse,
                conn_training,
                run_id,
                "100",
                "50",
            )

    def test_publication_rolls_back_completely_on_duplicate_registration(
        self, warehouse, connect_as
    ):
        # the champion fixture's run is already registered: publishing a second run
        # whose registry rows collide with an existing (run_id, model_name) fails
        # atomically - no partial permanent records
        conn_training = connect_as("role_training")
        run_id = f"it_run_rollback_{_suffix()}"
        _publish_run(
            warehouse,
            conn_training,
            run_id,
            "100",
            "50",
        )
        # the second publication of the SAME run_id is refused at the source
        with pytest.raises(psycopg.errors.RaiseException, match="already published"):
            _publish_run(
                warehouse,
                conn_training,
                run_id,
                "100",
                "50",
            )
        admin = psycopg.connect(**warehouse["conninfo"])
        assert (
            admin.execute(
                "select count(*) from forecast_output.forecast_runs where run_id = %s",
                (run_id,),
            ).fetchone()[0]
            == 2
        )  # exactly the first publication's rows, nothing added

    def test_staging_batches_are_isolated(self, warehouse, connect_as):
        # unique batch ids + batch-scoped cleanup: publishing batch A consumes
        # only A's staged rows; a concurrently staged batch B is untouched and
        # publishes cleanly afterwards
        conn = connect_as("role_training")
        batch_a = _stage_batch(
            conn,
            f"it_run_iso_a_{_suffix()}",
            "100",
            "50",
        )
        batch_b = _stage_batch(
            conn,
            f"it_run_iso_b_{_suffix()}",
            "100",
            "45",
        )
        assert batch_a["batch_id"] != batch_b["batch_id"]

        _publish_batch(conn, batch_a)
        admin = psycopg.connect(**warehouse["conninfo"])
        assert (
            admin.execute(
                "select count(*) from forecast_output.forecast_lines where run_id = %s",
                (batch_a["run_id"],),
            ).fetchone()[0]
            == batch_a["staged_lines"]
        )
        assert (
            admin.execute(
                "select count(*) from publication_staging.lines where batch_id = %s",
                (batch_a["batch_id"],),
            ).fetchone()[0]
            == 0
        )
        # batch B: completely untouched by A's publication
        assert (
            admin.execute(
                "select count(*) from publication_staging.lines where batch_id = %s",
                (batch_b["batch_id"],),
            ).fetchone()[0]
            == batch_b["staged_lines"]
        )
        assert (
            admin.execute(
                "select count(*) from publication_staging.artifacts where batch_id = %s",
                (batch_b["batch_id"],),
            ).fetchone()[0]
            == batch_b["staged_artifacts"]
        )

        _publish_batch(conn, batch_b)
        assert (
            admin.execute(
                "select count(*) from forecast_output.forecast_lines where run_id = %s",
                (batch_b["run_id"],),
            ).fetchone()[0]
            == batch_b["staged_lines"]
        )
        assert (
            admin.execute(
                "select count(*) from publication_staging.lines where batch_id = %s",
                (batch_b["batch_id"],),
            ).fetchone()[0]
            == 0
        )
        admin.close()

    def test_simultaneous_publications_serialize_without_cross_consumption(
        self, warehouse, connect_as
    ):
        # two publications at once: the second must WAIT on the publication
        # serialization lock (lock timeout proves the wait), then both land
        # completely - each run's permanent rows equal exactly its own staged
        # batch, proving neither publication consumed the other's rows
        conn_a = connect_as("role_training")
        conn_b = connect_as("role_training")
        batch_a = _stage_batch(
            conn_a,
            f"it_run_sim_a_{_suffix()}",
            "100",
            "50",
        )
        batch_b = _stage_batch(
            conn_b,
            f"it_run_sim_b_{_suffix()}",
            "100",
            "45",
        )

        # session A: publication in flight, uncommitted, holding the lock
        conn_a.execute("begin")
        conn_a.execute(
            _PUBLISH_SQL,
            (
                batch_a["batch_id"],
                batch_a["run_id"],
                "0" * 64,
                "fixture-snapshot-id",
                batch_a["metrics"],
            ),
        )
        # session B: must wait for A (advisory xact lock + table lock)
        conn_b.execute("set lock_timeout = '1s'")
        with pytest.raises(psycopg.errors.LockNotAvailable, match="lock timeout"):
            conn_b.execute(
                _PUBLISH_SQL,
                (
                    batch_b["batch_id"],
                    batch_b["run_id"],
                    "0" * 64,
                    "fixture-snapshot-id",
                    batch_b["metrics"],
                ),
            )
        # A commits: its publication lands; B then succeeds
        conn_a.commit()
        conn_b.execute(
            _PUBLISH_SQL,
            (
                batch_b["batch_id"],
                batch_b["run_id"],
                "0" * 64,
                "fixture-snapshot-id",
                batch_b["metrics"],
            ),
        )
        conn_b.commit()

        admin = psycopg.connect(**warehouse["conninfo"])
        for batch in (batch_a, batch_b):
            landed = admin.execute(
                "select count(*) from forecast_output.forecast_lines where run_id = %s",
                (batch["run_id"],),
            ).fetchone()[0]
            assert landed == batch["staged_lines"], batch["run_id"]
            runs = admin.execute(
                "select count(*) from forecast_output.forecast_runs where run_id = %s",
                (batch["run_id"],),
            ).fetchone()[0]
            assert runs == 2, batch["run_id"]  # naive + hist_gradient_boosting
            staged_left = admin.execute(
                "select count(*) from publication_staging.lines where batch_id = %s",
                (batch["batch_id"],),
            ).fetchone()[0]
            assert staged_left == 0, batch["batch_id"]
        admin.close()

    def test_second_registration_failure_rolls_back_completely(self, warehouse, connect_as):
        # the SECOND candidate registration fails mid-publication: the whole
        # transaction rolls back - no forecast_runs rows, no prediction lines, no
        # registry rows, no artifacts, no audit records - the staged batch is
        # RESTORED (the consuming transaction aborted), and the caller's failure
        # handler then purges it: no partial permanent records, no orphaned
        # staging rows anywhere (the purge is the 8.2b protocol, demonstrated)
        conn = connect_as("role_training")
        batch = _stage_batch(
            conn,
            f"it_run_second_{_suffix()}",
            "100",
            "40",
            extra_models=[("ridge_log1p", "45")],
        )
        admin = psycopg.connect(**warehouse["conninfo"])
        admin.execute(
            """
            create function forecast_output.it_fail_on_second_registration() returns trigger
            language plpgsql as $fn$
            begin
                if (select count(*) from forecast_output.model_registry
                    where run_id = NEW.run_id) >= 1 then
                    raise exception 'test-injected second-registration failure for run %',
                        NEW.run_id;
                end if;
                return NEW;
            end $fn$;
            """
        )
        admin.execute(
            "create trigger trg_it_fail_second_reg before insert on forecast_output.model_registry "
            "for each row execute function forecast_output.it_fail_on_second_registration()"
        )
        admin.commit()
        try:
            with pytest.raises(
                psycopg.errors.RaiseException, match="second-registration failure"
            ) as excinfo:
                _publish_batch(conn, batch)
            assert excinfo.value.sqlstate == "P0001"
            # NOTHING permanent survived the rollback
            for table in ("forecast_runs", "forecast_lines", "model_registry", "model_artifacts"):
                assert (
                    admin.execute(
                        f"select count(*) from forecast_output.{table} where run_id = %s",
                        (batch["run_id"],),
                    ).fetchone()[0]
                    == 0
                ), table
            assert (
                admin.execute(
                    "select count(*) from forecast_output.registry_audit a "
                    "join forecast_output.model_registry r on r.registry_id = a.registry_id "
                    "where r.run_id = %s",
                    (batch["run_id"],),
                ).fetchone()[0]
                == 0
            )
            # the staged batch was RESTORED intact (the consuming tx aborted)
            assert (
                admin.execute(
                    "select count(*) from publication_staging.lines where batch_id = %s",
                    (batch["batch_id"],),
                ).fetchone()[0]
                == batch["staged_lines"]
            )
            assert (
                admin.execute(
                    "select count(*) from publication_staging.artifacts where batch_id = %s",
                    (batch["batch_id"],),
                ).fetchone()[0]
                == batch["staged_artifacts"]
            )
            # the caller's failure handler purges the batch: no orphaned staging rows
            conn.execute(
                "delete from publication_staging.lines where batch_id = %s",
                (batch["batch_id"],),
            )
            conn.execute(
                "delete from publication_staging.artifacts where batch_id = %s",
                (batch["batch_id"],),
            )
            assert (
                admin.execute(
                    "select count(*) from publication_staging.lines where batch_id = %s",
                    (batch["batch_id"],),
                ).fetchone()[0]
                == 0
            )
            assert (
                admin.execute(
                    "select count(*) from publication_staging.artifacts where batch_id = %s",
                    (batch["batch_id"],),
                ).fetchone()[0]
                == 0
            )
        finally:
            admin.execute(
                "drop trigger if exists trg_it_fail_second_reg on forecast_output.model_registry"
            )
            admin.execute(
                "drop function if exists forecast_output.it_fail_on_second_registration()"
            )
            admin.commit()

    def test_publish_refuses_checksum_mismatch(self, warehouse, connect_as):
        # the database recomputes sha256 from the artifact bytes themselves; a
        # declared checksum that does not match the stored bytes refuses the
        # publication before anything permanent is written
        conn = connect_as("role_training")
        batch = _stage_batch(
            conn,
            f"it_run_sha_{_suffix()}",
            "100",
            "40",
        )
        # tamper with the DECLARED checksum (delete + re-insert: training has no
        # UPDATE on staging - least privilege holds even for the tamper path)
        rows = conn.execute(
            "select batch_id, run_id, model_name, artifact_b64, feature_list::text "
            "from publication_staging.artifacts where batch_id = %s",
            (batch["batch_id"],),
        ).fetchall()
        conn.execute(
            "delete from publication_staging.artifacts where batch_id = %s",
            (batch["batch_id"],),
        )
        for batch_id, run_id, model_name, artifact_b64, feature_list in rows:
            conn.execute(
                "insert into publication_staging.artifacts "
                "(batch_id, run_id, model_name, artifact_b64, artifact_sha256, feature_list) "
                "values (%s, %s, %s, %s, %s, %s::jsonb)",
                (batch_id, run_id, model_name, artifact_b64, "a" * 64, feature_list),
            )

        with pytest.raises(psycopg.errors.RaiseException, match="checksum mismatch") as excinfo:
            _publish_batch(conn, batch)
        assert excinfo.value.sqlstate == "P0001"
        admin = psycopg.connect(**warehouse["conninfo"])
        for table in ("forecast_runs", "forecast_lines", "model_registry", "model_artifacts"):
            assert (
                admin.execute(
                    f"select count(*) from forecast_output.{table} where run_id = %s",
                    (batch["run_id"],),
                ).fetchone()[0]
                == 0
            ), table
        # the staged batch remains (the caller may correct and retry)
        assert (
            admin.execute(
                "select count(*) from publication_staging.lines where batch_id = %s",
                (batch["batch_id"],),
            ).fetchone()[0]
            == batch["staged_lines"]
        )
        admin.close()

    def test_publish_refuses_when_storage_cap_exceeded(self, warehouse, connect_as):
        # the in-transaction admission check uses refreshed database measurements
        # (pg_database_size inside the publication tx, under the lock) plus the
        # staged batch's ACTUAL bytes. The cap itself comes from the
        # owner-controlled registry_config table: the TRAINING role cannot lower
        # or raise it, so the refusal is driven administratively here
        conn = connect_as("role_training")
        batch = _stage_batch(
            conn,
            f"it_run_cap_{_suffix()}",
            "100",
            "40",
        )
        admin = psycopg.connect(**warehouse["conninfo"])
        admin.execute(
            "update forecast_output.registry_config "
            "set value = to_jsonb(1000::bigint), updated_by = 'it' "
            "where key = 'storage_admission_cap_bytes'"
        )
        admin.commit()
        with pytest.raises(
            psycopg.errors.RaiseException, match="storage admission refused"
        ) as excinfo:
            _publish_batch(conn, batch)
        assert excinfo.value.sqlstate == "P0001"
        for table in ("forecast_runs", "forecast_lines", "model_registry", "model_artifacts"):
            assert (
                admin.execute(
                    f"select count(*) from forecast_output.{table} where run_id = %s",
                    (batch["run_id"],),
                ).fetchone()[0]
                == 0
            ), table
        # restore the configured cap
        admin.execute(
            "update forecast_output.registry_config "
            "set value = to_jsonb(419430400::bigint), updated_by = 'it' "
            "where key = 'storage_admission_cap_bytes'"
        )
        admin.commit()
        # retry with the default cap: the identical batch publishes cleanly
        _publish_batch(conn, batch)
        admin = psycopg.connect(**warehouse["conninfo"])
        assert (
            admin.execute(
                "select count(*) from forecast_output.forecast_lines where run_id = %s",
                (batch["run_id"],),
            ).fetchone()[0]
            == batch["staged_lines"]
        )
        admin.close()

    def test_caller_cannot_raise_storage_cap_via_guc(self, warehouse, connect_as):
        # a placeholder GUC is settable by ANY session - which is exactly why the
        # cap does NOT come from one: setting it to a huge value must not bypass
        # the owner-controlled admission threshold
        conn = connect_as("role_training")
        batch = _stage_batch(
            conn,
            f"it_run_guc_{_suffix()}",
            "100",
            "40",
        )
        admin = psycopg.connect(**warehouse["conninfo"])
        admin.execute(
            "update forecast_output.registry_config "
            "set value = to_jsonb(1000::bigint), updated_by = 'it' "
            "where key = 'storage_admission_cap_bytes'"
        )
        admin.commit()
        conn.execute("set app.storage_admission_cap_bytes = '999999999999999'")
        with pytest.raises(psycopg.errors.RaiseException, match="storage admission refused"):
            _publish_batch(conn, batch)
        admin.execute(
            "update forecast_output.registry_config "
            "set value = to_jsonb(419430400::bigint), updated_by = 'it' "
            "where key = 'storage_admission_cap_bytes'"
        )
        admin.commit()
        conn.execute(
            "delete from publication_staging.lines where batch_id = %s",
            (batch["batch_id"],),
        )
        conn.execute(
            "delete from publication_staging.artifacts where batch_id = %s",
            (batch["batch_id"],),
        )
        admin.close()

    def test_staging_sandbox_is_shared_within_training_role(self, warehouse, connect_as):
        # DOCUMENTED LIMITATION, pinned as an executable expectation: staging
        # access is table-wide, so a second role_training session can delete
        # another session's staged batch. The publication path stays FAIL-SAFE:
        # the emptied batch is refused outright, never partially published
        conn_a = connect_as("role_training")
        conn_b = connect_as("role_training")
        batch = _stage_batch(
            conn_a,
            f"it_run_sbx_{_suffix()}",
            "100",
            "40",
        )
        conn_b.execute(
            "delete from publication_staging.lines where batch_id = %s",
            (batch["batch_id"],),
        )
        conn_b.execute(
            "delete from publication_staging.artifacts where batch_id = %s",
            (batch["batch_id"],),
        )
        admin = psycopg.connect(**warehouse["conninfo"])
        assert (
            admin.execute(
                "select count(*) from publication_staging.lines where batch_id = %s",
                (batch["batch_id"],),
            ).fetchone()[0]
            == 0
        )
        admin.close()
        with pytest.raises(psycopg.errors.RaiseException, match="empty or missing"):
            _publish_batch(conn_a, batch)

    def test_staging_and_publication_in_one_transaction_is_crash_safe(self, warehouse, connect_as):
        # the 8.2b flow: staging COPY and the publication in ONE transaction.
        # COMMIT publishes everything atomically; a crash (connection loss /
        # rollback) before the commit leaves NOTHING anywhere - no committed
        # orphaned staging rows, no partial permanent records
        conn = connect_as("role_training")
        admin = psycopg.connect(**warehouse["conninfo"])
        # committed path: stage + publish + commit - everything lands
        conn.execute("begin")
        batch = _stage_batch(conn, f"it_run_1tx_{_suffix()}", "100", "40", commit=False)
        _publish_batch(conn, batch)
        conn.commit()
        assert (
            admin.execute(
                "select count(*) from forecast_output.forecast_lines where run_id = %s",
                (batch["run_id"],),
            ).fetchone()[0]
            == batch["staged_lines"]
        )
        # crash path: the same pattern, but the process dies before the commit
        conn.execute("begin")
        batch2 = _stage_batch(conn, f"it_run_1tx_{_suffix()}", "100", "40", commit=False)
        _publish_batch(conn, batch2)
        conn.rollback()
        for table in ("forecast_runs", "forecast_lines", "model_registry", "model_artifacts"):
            assert (
                admin.execute(
                    f"select count(*) from forecast_output.{table} where run_id = %s",
                    (batch2["run_id"],),
                ).fetchone()[0]
                == 0
            ), table
        assert (
            admin.execute(
                "select count(*) from publication_staging.lines where batch_id = %s",
                (batch2["batch_id"],),
            ).fetchone()[0]
            == 0
        )
        admin.close()


class TestRegistration:
    def test_register_candidate_for_trained_run(self, warehouse, connect_as):
        # the legacy/bootstrap path: an already-published run (written directly by
        # the pre-8.2 training flow) is registered via register_candidate by a
        # privileged session
        admin = psycopg.connect(**warehouse["conninfo"])
        wmape = admin.execute(
            "select wmape_test from forecast_output.forecast_runs "
            "where run_id = %s and model_name = 'hist_gradient_boosting'",
            (warehouse["trained_run_id"],),
        ).fetchone()[0]
        naive = admin.execute(
            "select wmape_test from forecast_output.forecast_runs "
            "where run_id = %s and model_name = 'seasonal_naive'",
            (warehouse["trained_run_id"],),
        ).fetchone()[0]
        # registry-owner-only invocation (section 9): the migration role
        # registers historical runs; no operational role can reach this path
        registry_id = admin.execute(
            "select forecast_output.register_candidate(%s, 'hist_gradient_boosting', "
            "'0000000000000000000000000000000000000000000000000000000000000000', "
            "'fixture-snapshot-id', date '2012-02-01', date '2015-12-31', "
            "date '2016-01-01', date '2016-06-30', '{}'::jsonb, 'fixture-lock-sha', "
            "%s, %s - %s, 'it-initiator')",
            (warehouse["trained_run_id"], wmape, naive, wmape),
        ).fetchone()[0]
        admin.commit()
        status = admin.execute(
            "select status from forecast_output.v_model_registry_metadata where registry_id = %s",
            (registry_id,),
        ).fetchone()[0]
        assert status == "candidate"

    def test_register_requires_published_predictions(self, warehouse, connect_as):
        # 8.1 guarantee preserved on the legacy path: register_candidate refuses a
        # run that has no published predictions - exercised via the deployment-only
        # EXECUTE grant (training lost this capability with the atomic publication)
        conn = psycopg.connect(**warehouse["conninfo"])
        with pytest.raises(psycopg.errors.RaiseException) as excinfo:
            conn.execute(
                "select forecast_output.register_candidate(%s, 'hist_gradient_boosting', "
                "'0000000000000000000000000000000000000000000000000000000000000000', "
                "'fixture-snapshot-id', date '2012-02-01', date '2015-12-31', "
                "date '2016-01-01', date '2016-06-30', '{}'::jsonb, 'fixture-lock-sha', "
                "50, 50, 'it-initiator')",
                (f"it_run_ghost_{_suffix()}",),
            )
        assert excinfo.value.sqlstate == "P0001"
        assert "no published predictions" in str(excinfo.value)


class TestPromotion:
    def test_promote_champion_and_exactly_one_active(self, warehouse, connect_as, champion):
        conn = connect_as("role_deploy")
        count = conn.execute(
            "select count(*) from forecast_output.v_model_registry_metadata where status = 'active'"
        ).fetchone()[0]
        assert count == 1
        active = conn.execute(
            "select model_name from forecast_output.v_model_registry_metadata "
            "where status = 'active'"
        ).fetchone()[0]
        assert active == "hist_gradient_boosting"
        actions = [
            r[0]
            for r in conn.execute(
                "select action from forecast_output.registry_audit "
                "where registry_id = %s order by audit_id",
                (champion["registry_id"],),
            )
        ]
        assert actions == ["registered", "promoted"]

    def test_promote_nonexistent_candidate(self, connect_as):
        conn = connect_as("role_deploy")
        with pytest.raises(psycopg.errors.RaiseException, match="not a candidate"):
            _promote(conn, 999999999)

    def test_champion_challenger_blocks_inferior_candidate(self, warehouse, connect_as, champion):
        conn = connect_as("role_training")
        run_id = f"it_run_inferior_{_suffix()}"
        # naive weak (100) so the naive gate passes; candidate worse than champion (50)
        _publish_run(warehouse, conn, run_id, "100", "60")
        conn_deploy = connect_as("role_deploy")
        registry_id = conn_deploy.execute(
            "select registry_id from forecast_output.v_model_registry_metadata "
            "where run_id = %s and model_name = 'hist_gradient_boosting'",
            (run_id,),
        ).fetchone()[0]
        with pytest.raises(psycopg.errors.RaiseException, match="champion-challenger"):
            _promote(conn_deploy, registry_id)

    def test_naive_gate_blocks_candidate_losing_to_naive(self, warehouse, connect_as, champion):
        conn = connect_as("role_training")
        run_id = f"it_run_loser_{_suffix()}"
        # candidate (60) loses to naive (30): naive gate fires before champion check
        _publish_run(warehouse, conn, run_id, "30", "60")
        conn_deploy = connect_as("role_deploy")
        registry_id = conn_deploy.execute(
            "select registry_id from forecast_output.v_model_registry_metadata "
            "where run_id = %s and model_name = 'hist_gradient_boosting'",
            (run_id,),
        ).fetchone()[0]
        with pytest.raises(psycopg.errors.RaiseException, match="quality gate failed"):
            _promote(conn_deploy, registry_id)

    def test_population_mismatch_blocks_promotion(self, warehouse, connect_as, champion):
        # Step 8.3: the trusted-window validation makes every sanctioned
        # publication cover the exact snapshot panel, so a population-mismatched
        # candidate can no longer even be published; the promotion's population-
        # equality gate (a genuine key-level comparison of the candidate's and
        # champion's stored predictions inside the champion's evaluation window)
        # is verified against an OWNER-constructed legacy candidate whose stored
        # lines cover only one month (the pre-registry write path, simulated
        # while unregistered). No state change: the row is never promoted, so
        # the test stays order-independent.
        conn_admin = psycopg.connect(**warehouse["conninfo"])
        legacy_run = f"it_run_partial_{_suffix()}"
        conn_admin.execute(
            "insert into forecast_output.forecast_lines "
            "(run_id, model_name, product_code, target_month, predicted_demand, actual_demand) "
            "select %s, 'hist_gradient_boosting', product_code, month, "
            "target_order_demand * 0.6, target_order_demand "
            "from marts.fct_feature_snapshot_monthly "
            "where dataset_split = 'test' and month = date '2016-01-01'",
            (legacy_run,),
        )
        conn_admin.execute(
            "insert into forecast_output.forecast_runs "
            "(run_id, model_name, wmape_test) "
            "values (%s, 'seasonal_naive', 14.8), (%s, 'hist_gradient_boosting', 11.0)",
            (legacy_run, legacy_run),
        )
        conn_admin.execute(
            "insert into forecast_output.model_registry "
            "(run_id, model_name, status, git_commit_sha, training_snapshot_id, "
            "train_period, test_period, hyperparameters, dependency_lock_sha, "
            "git_dirty, generator_version, wmape_test, fva, legacy) "
            "values (%s, 'hist_gradient_boosting', 'candidate', '0', 'legacy', "
            "daterange(date '2012-02-01', date '2016-01-01', '[)'), "
            "daterange(date '2016-01-01', date '2016-07-01', '[)'), "
            "'{}', '0', false, 'legacy', 11.0, 3.8, true)",
            (legacy_run,),
        )
        conn_admin.commit()
        registry_id = _legacy_registry_id(conn_admin, legacy_run)
        conn_deploy = connect_as("role_deploy")
        with pytest.raises(psycopg.errors.RaiseException, match="evaluation populations differ"):
            _promote(conn_deploy, registry_id)

    def test_promotion_is_serialized_via_advisory_lock(self, warehouse, connect_as, champion):
        conn_a = connect_as("role_deploy")
        conn_b = connect_as("role_deploy")
        conn_training = connect_as("role_training")
        run_id = f"it_run_serial_{_suffix()}"
        published = _publish_run(warehouse, conn_training, run_id, "100", "45")
        registry_id = published["registry_ids"]["hist_gradient_boosting"]
        # hold the registry advisory lock on connection A
        conn_a.execute("begin")
        conn_a.execute("select pg_advisory_xact_lock(hashtext('forecast_output.model_registry'))")
        conn_b.execute("set lock_timeout = '1s'")
        with pytest.raises(psycopg.errors.LockNotAvailable, match="lock timeout"):
            conn_b.execute(
                "select forecast_output.promote_candidate(%s, 'it', 'it', now(), 1.0)",
                (registry_id,),
            )
        # release the lock BEFORE the retry promotion - otherwise this test
        # deadlocks against itself (conn_a holds the lock, conn_b waits forever)
        conn_a.execute("rollback")
        conn_a.close()
        # after the lock is released the promotion succeeds
        _promote(conn_b, registry_id)
        conn_b.close()

    def test_mid_flight_failure_rolls_back_completely(self, warehouse, connect_as, champion):
        # failure injection is EPHEMERAL-TEST-ONLY: a test-installed trigger on the
        # audit table raises when a custom GUC is set - the production promote
        # function carries no test seams. The audit INSERT happens after the
        # incumbent is retired, so this proves the whole transaction rolls back.
        conn_admin = psycopg.connect(**warehouse["conninfo"])
        conn_admin.execute(
            """
            create or replace function forecast_output.it_fail_on_promoted_audit() returns trigger
            language plpgsql as $fn$
            begin
                if current_setting('app.it_fail_after_promote', true) = 'on' then
                    raise exception 'test-injected failure after retirement';
                end if;
                return new;
            end $fn$;
            """
        )
        conn_admin.execute(
            """
            create trigger trg_it_fail_on_promoted_audit
            before insert on forecast_output.registry_audit
            for each row execute function forecast_output.it_fail_on_promoted_audit()
            """
        )
        conn_admin.commit()
        try:
            conn = connect_as("role_deploy")
            conn_training = connect_as("role_training")
            run_id = f"it_run_seam_{_suffix()}"
            published = _publish_run(
                warehouse,
                conn_training,
                run_id,
                "100",
                "40",
            )
            registry_id = published["registry_ids"]["hist_gradient_boosting"]
            active_before = _active_registry_id(conn)
            with pytest.raises(psycopg.errors.RaiseException, match="test-injected failure"):
                conn.execute("begin")
                conn.execute("set local app.it_fail_after_promote = 'on'")
                conn.execute(
                    "select forecast_output.promote_candidate(%s, 'it', 'it', now(), 1.0)",
                    (registry_id,),
                )
            conn.rollback()
            # full rollback: the ACTIVE MODEL IS UNCHANGED (whatever it was), the
            # candidate is untouched, and no promoted audit row exists
            assert _active_registry_id(conn) == active_before
            assert (
                conn.execute(
                    "select status from forecast_output.v_model_registry_metadata "
                    "where registry_id = %s",
                    (registry_id,),
                ).fetchone()[0]
                == "candidate"
            )
            assert (
                conn.execute(
                    "select count(*) from forecast_output.registry_audit "
                    "where registry_id = %s and action = 'promoted'",
                    (registry_id,),
                ).fetchone()[0]
                == 0
            )
        finally:
            conn_admin.execute(
                "drop trigger if exists trg_it_fail_on_promoted_audit on forecast_output.registry_audit"
            )
            conn_admin.execute(
                "drop function if exists forecast_output.it_fail_on_promoted_audit()"
            )
            conn_admin.commit()


class TestRollback:
    def test_rollback_positive_with_audit(self, warehouse, connect_as, champion):
        conn_training = connect_as("role_training")
        run_id = f"it_run_second_{_suffix()}"
        # 40 beats the current active champion (45 from the serialization test)
        published = _publish_run(warehouse, conn_training, run_id, "100", "40")
        second = published["registry_ids"]["hist_gradient_boosting"]
        conn_deploy = connect_as("role_deploy")
        _promote(conn_deploy, second)  # active = second; champion retired
        assert _active_registry_id(conn_deploy) == second
        result = _rollback(conn_deploy, champion["registry_id"])  # back to the first
        assert "rolled back" in result
        assert _active_registry_id(conn_deploy) == champion["registry_id"]
        # audit semantics: the ROLLBACK TARGET was re-promoted ('promoted'); the
        # superseded model was retired via the rollback ('rolled_back')
        champ_actions = [
            r[0]
            for r in conn_deploy.execute(
                "select action from forecast_output.registry_audit "
                "where registry_id = %s order by audit_id",
                (champion["registry_id"],),
            )
        ]
        assert champ_actions[-1] == "promoted"
        second_actions = [
            r[0]
            for r in conn_deploy.execute(
                "select action from forecast_output.registry_audit "
                "where registry_id = %s order by audit_id",
                (second,),
            )
        ]
        assert "rolled_back" in second_actions

    def test_rollback_horizon_mismatch_aborts(self, warehouse, connect_as, champion):
        # a 5-month candidate can no longer become active through the sanctioned
        # path (the promotion's population-equality gate refuses it against a
        # 6-month champion) - so the horizon-mismatch state is created DIRECTLY
        # via admin SQL, simulating a legacy registry row, and the rollback
        # function's own horizon precheck is verified against it
        conn_admin = psycopg.connect(**warehouse["conninfo"])
        conn_training = connect_as("role_training")
        run_id = f"it_run_short_{_suffix()}"
        _publish_run(
            warehouse,
            conn_training,
            run_id,
            "100",
            "40",
        )
        # Step 8.3: the sanctioned publication can no longer produce a
        # horizon-mismatched candidate (the trusted-window validation pins every
        # publication to the full snapshot panel, so every registered run serves
        # identical months). The mismatched state is created by the OWNER
        # simulating a legacy registry row: a partial-line run (one month,
        # written directly while unregistered - the pre-registry path) with a
        # retired registry row - and the rollback function's horizon precheck,
        # which compares the target's served months against the active model's,
        # is what the test verifies
        legacy_run = f"it_run_legacy_{_suffix()}"
        conn_admin.execute(
            "insert into forecast_output.forecast_lines "
            "(run_id, model_name, product_code, target_month, predicted_demand, actual_demand) "
            "select %s, 'hist_gradient_boosting', product_code, month, "
            "target_order_demand * 0.6, target_order_demand "
            "from marts.fct_feature_snapshot_monthly "
            "where dataset_split = 'test' and month = date '2016-01-01'",
            (legacy_run,),
        )
        conn_admin.execute(
            "insert into forecast_output.forecast_runs "
            "(run_id, model_name, wmape_test) "
            "values (%s, 'seasonal_naive', 14.8), (%s, 'hist_gradient_boosting', 40.0)",
            (legacy_run, legacy_run),
        )
        conn_admin.execute(
            "insert into forecast_output.model_registry "
            "(run_id, model_name, status, git_commit_sha, training_snapshot_id, "
            "train_period, test_period, hyperparameters, dependency_lock_sha, "
            "git_dirty, generator_version, wmape_test, fva, legacy) "
            "values (%s, 'hist_gradient_boosting', 'retired', '0', 'legacy', "
            "daterange(date '2012-02-01', date '2016-01-01', '[)'), "
            "daterange(date '2016-01-01', date '2016-02-01', '[)'), "
            "'{}', '0', false, 'legacy', 40.0, 60.0, true)",
            (legacy_run,),
        )
        conn_admin.commit()
        conn_deploy = connect_as("role_deploy")
        with pytest.raises(psycopg.errors.RaiseException, match="horizon incompatible"):
            _rollback(conn_deploy, _legacy_registry_id(conn_admin, legacy_run))
        # unchanged: the champion is still active
        assert _active_registry_id(conn_deploy) == champion["registry_id"]

    def test_rollback_without_active_model(self, warehouse, connect_as, champion):
        conn = connect_as("role_deploy")
        with pytest.raises(psycopg.errors.RaiseException, match="not a retired model"):
            _rollback(conn, 999999999)


def _legacy_registry_id(conn_admin, run_id):
    return conn_admin.execute(
        "select registry_id from forecast_output.model_registry where run_id = %s",
        (run_id,),
    ).fetchone()[0]


class TestAuditImmutability:
    def test_audit_update_delete_denied(self, warehouse, connect_as, champion):
        conn = connect_as("role_deploy")
        audit_id = conn.execute(
            "select audit_id from forecast_output.registry_audit limit 1"
        ).fetchone()[0]
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute(
                "update forecast_output.registry_audit set action = 'tampered' where audit_id = %s",
                (audit_id,),
            )
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute(
                "delete from forecast_output.registry_audit where audit_id = %s", (audit_id,)
            )


class TestTruncateSafeguards:
    def test_operational_roles_lack_truncate_grant(self, warehouse):
        conn = psycopg.connect(**warehouse["conninfo"])
        for role in ("role_training", "role_deploy", "role_monitor", "role_reporting", "public"):
            for table in ("forecast_lines", "forecast_runs", "model_registry", "registry_audit"):
                assert not conn.execute(
                    "select has_table_privilege(%s, %s, 'TRUNCATE')",
                    (role, f"forecast_output.{table}"),
                ).fetchone()[0], (role, table)

    def test_truncate_registered_predictions_refused_even_for_admin(self, warehouse, champion):
        # row triggers do not fire on TRUNCATE; the statement-level trigger does,
        # and it fires even for a privileged session
        conn = psycopg.connect(**warehouse["conninfo"])
        with pytest.raises(psycopg.errors.RaiseException, match="TRUNCATE refused"):
            conn.execute("truncate forecast_output.forecast_lines")
        conn.rollback()  # the refused truncate aborted this transaction
        with pytest.raises(psycopg.errors.RaiseException, match="TRUNCATE refused"):
            conn.execute("truncate forecast_output.forecast_runs")

    def test_truncate_audit_refused_always(self, warehouse):
        conn = psycopg.connect(**warehouse["conninfo"])
        with pytest.raises(psycopg.errors.RaiseException, match="append-only"):
            conn.execute("truncate forecast_output.registry_audit")


class TestSealing:
    def test_inflight_staged_row_commits_before_seal_then_direct_insert_denied(
        self, warehouse, connect_as
    ):
        # two-session race around the SEALING of a fresh run: an in-flight staged
        # row commits BEFORE the seal (the publication waits for it via its
        # SELECT FOR UPDATE on the staged batch - it cannot race past it), and
        # after the seal NO role can write predictions directly (the direct
        # forecast_lines INSERT is denied by grants - the trigger is the second
        # line of defense on the definer path)
        conn_training = connect_as("role_training")
        run_id = f"it_run_race_{_suffix()}"
        batch_id = f"batch_{run_id}"
        buf = io.BytesIO()
        joblib.dump({"kind": "race-artifact", "run_id": run_id}, buf)
        artifact_bytes = buf.getvalue()
        artifact_b64 = base64.b64encode(artifact_bytes).decode()

        # session A: stage the batch, then hold ONE extra staged row uncommitted
        info_a = dict(warehouse["conninfo"])
        info_a["user"] = "role_training"
        info_a["password"] = warehouse["role_passwords"]["role_training"]
        conn_a = psycopg.connect(**info_a)
        with conn_a.cursor() as cur:
            cur.execute(
                "insert into publication_staging.lines "
                "(batch_id, run_id, model_name, product_code, target_month, "
                "predicted_demand, actual_demand) "
                "select %s, %s, m.model_name, s.product_code, s.month, "
                "s.target_order_demand * "
                "  (case m.model_name when 'seasonal_naive' then 1.0 else 0.6 end), "
                "s.target_order_demand "
                "from (values ('seasonal_naive'), ('ridge_log1p'), "
                "('hist_gradient_boosting')) m(model_name) "
                "cross join marts.fct_feature_snapshot_monthly s "
                "where s.dataset_split in ('train', 'test')",
                (batch_id, run_id),
            )
            for model_name in ("ridge_log1p", "hist_gradient_boosting"):
                cur.execute(
                    "insert into publication_staging.artifacts "
                    "(batch_id, run_id, model_name, artifact_b64, artifact_sha256, feature_list) "
                    "values (%s, %s, %s, %s, %s, %s::jsonb)",
                    (
                        batch_id,
                        run_id,
                        model_name,
                        artifact_b64,
                        hashlib.sha256(artifact_bytes).hexdigest(),
                        json.dumps(["ref_seasonal_demand_avg"]),
                    ),
                )
        conn_a.commit()
        conn_a.execute("begin")
        # the in-flight row belongs to a DIFFERENT batch: the table-level lock
        # is what the publication waits on, so the row's batch is irrelevant to
        # the race - and keeping it out of the published batch keeps the trusted
        # population validation satisfied
        inflight_batch = f"batch_inflight_{uuid.uuid4().hex[:8]}"
        conn_a.execute(
            "insert into publication_staging.lines "
            "(batch_id, run_id, model_name, product_code, target_month, predicted_demand, actual_demand) "
            "values (%s, %s, 'hist_gradient_boosting', 'Product_A', date '2016-06-01', 1, 1)",
            (inflight_batch, f"run_inflight_{uuid.uuid4().hex[:8]}"),
        )

        # session B: the publication must WAIT for A (SELECT FOR UPDATE vs the
        # uncommitted row) - the lock timeout proves the wait instead of a skip.
        # the publisher is role_training: publication is a training capability
        conn_b = connect_as("role_training")
        conn_b.execute("set lock_timeout = '1s'")
        with pytest.raises(psycopg.errors.LockNotAvailable, match="lock timeout"):
            conn_b.execute(
                "select forecast_output.publish_training_run(%s, %s, %s, false, %s, "
                "date '2012-02-01', date '2015-12-31', date '2016-01-01', date '2016-06-30', "
                "'{}'::jsonb, 'sha', 'v', %s::jsonb, 'it')",
                (
                    batch_id,
                    run_id,
                    "0" * 64,
                    "fixture-snapshot-id",
                    (
                        '{"seasonal_naive": {"wmape_test": 0.0}, '
                        '"ridge_log1p": {"wmape_test": 40.0, "fva": -40.0}, '
                        '"hist_gradient_boosting": {"wmape_test": 40.0, "fva": -40.0}}'
                    ),
                ),
            )

        # A commits: the in-flight staged row lands (pre-seal - a legitimate part
        # of the batch); B's publication then succeeds and seals the run
        conn_a.commit()
        conn_a.close()
        conn_b.execute(
            "select forecast_output.publish_training_run(%s, %s, %s, false, %s, "
            "date '2012-02-01', date '2015-12-31', date '2016-01-01', date '2016-06-30', "
            "'{}'::jsonb, 'sha', 'v', %s::jsonb, 'it')",
            (
                batch_id,
                run_id,
                "0" * 64,
                "fixture-snapshot-id",
                (
                    '{"seasonal_naive": {"wmape_test": 0.0}, '
                        '"ridge_log1p": {"wmape_test": 40.0, "fva": -40.0}, '
                        '"hist_gradient_boosting": {"wmape_test": 40.0, "fva": -40.0}}'
                ),
            ),
        )
        conn_b.commit()

        # post-seal: NO role may write predictions directly
        with pytest.raises(psycopg.errors.InsufficientPrivilege, match="permission denied"):
            conn_training.execute(
                "insert into forecast_output.forecast_lines "
                "(run_id, model_name, product_code, target_month, predicted_demand, actual_demand) "
                "values (%s, 'hist_gradient_boosting', 'Product_A', date '2016-08-01', 1, 1)",
                (run_id,),
            )

    def test_multiple_models_of_same_run_sealed(self, warehouse, connect_as):
        # 8.1 guarantee preserved under the atomic publication: a run with TWO
        # deployable models registers both as candidates, and once sealed, NO
        # role may append predictions to EITHER model's run
        conn_training = connect_as("role_training")
        run_id = f"it_run_multi_{_suffix()}"
        _publish_run(
            warehouse,
            conn_training,
            run_id,
            "100",
            "40",
            extra_models=[("ridge_log1p", "42")],
        )
        admin = psycopg.connect(**warehouse["conninfo"])
        statuses = dict(
            admin.execute(
                "select model_name, status from forecast_output.model_registry "
                "where run_id = %s order by model_name",
                (run_id,),
            ).fetchall()
        )
        assert statuses == {"hist_gradient_boosting": "candidate", "ridge_log1p": "candidate"}
        admin.close()
        for role in ("role_training", "role_deploy", "role_monitor", "role_reporting"):
            conn = connect_as(role)
            with pytest.raises(psycopg.errors.InsufficientPrivilege, match="permission denied"):
                conn.execute(
                    "insert into forecast_output.forecast_lines "
                    "(run_id, model_name, product_code, target_month, predicted_demand, actual_demand) "
                    "values (%s, 'ridge_log1p', 'Product_A', date '2016-08-01', 1, 1)",
                    (run_id,),
                )


class TestReadScopes:
    def test_reporting_reads_marts_only(self, warehouse, connect_as):
        conn = connect_as("role_reporting")
        conn.execute("select count(*) from marts.fct_demand_monthly").fetchone()
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("select count(*) from forecast_output.model_artifacts")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("select count(*) from forecast_output.model_registry")

    def test_monitor_reads_metadata_view_not_artifact_bytes(self, warehouse, connect_as):
        conn = connect_as("role_monitor")
        conn.execute("select count(*) from forecast_output.v_model_registry_metadata").fetchone()
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("select artifact from forecast_output.model_artifacts limit 1")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("select artifact from forecast_output.model_registry limit 1")
        columns = [
            r[0]
            for r in conn.execute(
                "select column_name from information_schema.columns "
                "where table_schema = 'forecast_output' "
                "and table_name = 'v_model_registry_metadata'"
            ).fetchall()
        ]
        assert "artifact" not in columns and "artifact_sha256" not in columns

    def test_deploy_reads_metadata_view_and_runs(self, warehouse, connect_as):
        conn = connect_as("role_deploy")
        conn.execute("select count(*) from forecast_output.v_model_registry_metadata").fetchone()
        conn.execute("select count(*) from forecast_output.forecast_runs").fetchone()
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("select artifact from forecast_output.model_artifacts limit 1")

    def test_no_inherited_grants_on_sensitive_tables(self, warehouse):
        # deliberate exceptions: deploy/monitor/reporting may READ the audit trail
        readable = {("forecast_output.registry_audit", "SELECT")}
        conn = psycopg.connect(**warehouse["conninfo"])
        for role in ("role_training", "role_deploy", "role_monitor", "role_reporting", "public"):
            for table in ("model_artifacts", "model_registry", "registry_audit"):
                for privilege in ("SELECT", "INSERT", "UPDATE", "DELETE", "TRUNCATE"):
                    if (f"forecast_output.{table}", privilege) in readable:
                        continue
                    assert not conn.execute(
                        "select has_table_privilege(%s, %s, %s)",
                        (role, f"forecast_output.{table}", privilege),
                    ).fetchone()[0], (role, table, privilege)
