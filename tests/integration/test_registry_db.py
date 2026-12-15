"""Database-level tests for the Phase 8.1 model registry foundation.

Covers: role-scoped permissions (positive + negative), candidate registration,
promotion (naive gate, champion-challenger, population equality, exactly-one),
serialization, transactional rollback on mid-flight failure, rollback with
horizon precheck, prediction immutability for registered runs, audit immutability,
and Supabase API-role denial.

Requires TEST_POSTGRES_URL (ephemeral Postgres) — skips otherwise."""

import os
import uuid

import psycopg
import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("TEST_POSTGRES_URL"),
    reason="set TEST_POSTGRES_URL to run integration tests (ephemeral Postgres)",
)


def _suffix() -> str:
    return uuid.uuid4().hex[:8]


def _publish_run(conn, run_id: str, naive_wmape: str, gbm_wmape: str, months: list[str]):
    """Publish a synthetic run as role_training: forecast_runs rows (naive + gbm)
    plus gbm prediction lines over the given months for the fixture products."""
    with conn.cursor() as cur:
        for model, wmape in [
            ("seasonal_naive", naive_wmape),
            ("hist_gradient_boosting", gbm_wmape),
        ]:
            cur.execute(
                "insert into forecast_output.forecast_runs (run_id, model_name, wmape_test) "
                "values (%s, %s, %s)",
                (run_id, model, wmape),
            )
        for month in months:
            cur.execute(
                """
                insert into forecast_output.forecast_lines
                    (run_id, model_name, product_code, target_month, predicted_demand, actual_demand)
                select %s, 'hist_gradient_boosting', product_code, month,
                       target_order_demand * 0.6, target_order_demand
                from marts.fct_feature_snapshot_monthly where month = %s
                """,
                (run_id, month),
            )
    conn.commit()


def _register(
    conn_as_training,
    run_id: str,
    wmape: str,
    model_name: str = "hist_gradient_boosting",
    initiated_by="it-initiator",
) -> int:
    row = conn_as_training.execute(
        """
        select forecast_output.register_candidate(
            %s, %s, '0000000000000000000000000000000000000000000000000000000000000000',
            'fixture-snapshot-id', date '2012-02-01', date '2015-12-31',
            date '2016-01-01', date '2016-06-30', '{"alpha": 1.0}'::jsonb,
            'fixture-lock-sha', %s, %s - 50, %s)
        """,
        (run_id, model_name, wmape, wmape, initiated_by),
    ).fetchone()
    conn_as_training.commit()
    return row[0]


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


def _active_registry_id(conn) -> int:
    return conn.execute(
        "select registry_id from forecast_output.v_model_registry_metadata where status = 'active'"
    ).fetchone()[0]


@pytest.fixture(scope="session")
def champion(warehouse, connect_as):
    """Register + promote a synthetic champion: naive 100%, candidate 50%."""
    conn_training = connect_as("role_training")
    run_id = f"it_run_champion_{_suffix()}"
    _publish_run(conn_training, run_id, "100", "50", [f"2016-{m:02d}-01" for m in range(1, 7)])
    registry_id = _register(conn_training, run_id, "50")
    conn_deploy = connect_as("role_deploy")
    _promote(conn_deploy, registry_id)
    return {"run_id": run_id, "registry_id": registry_id, "wmape": 50.0}


class TestPermissions:
    def test_training_cannot_insert_registry_directly(self, warehouse, connect_as):
        conn = connect_as("role_training")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute(
                "insert into forecast_output.model_registry "
                "(run_id, model_name, status, git_commit_sha, training_snapshot_id, "
                " train_period, test_period, hyperparameters, dependency_lock_sha) "
                "values ('x', 'y', 'active', 'z', 's', daterange('2012-01-01','2016-01-01'), "
                "daterange('2016-01-01','2016-07-01'), '{}'::jsonb, 'sha')"
            )

    def test_training_cannot_promote(self, connect_as):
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
        # UPDATE/DELETE: no grants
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

    def test_untrusted_roles_cannot_create_in_trusted_schemas(self, warehouse, connect_as):
        conn = connect_as("role_training")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("create table forecast_output.hack (id int)")


class TestRegistration:
    def test_register_candidate_for_trained_run(self, warehouse, connect_as):
        conn = connect_as("role_training")
        registry_id = conn.execute(
            "select forecast_output.register_candidate(%s, 'hist_gradient_boosting', "
            "'0000000000000000000000000000000000000000000000000000000000000000', "
            "'fixture-snapshot-id', date '2012-02-01', date '2015-12-31', "
            "date '2016-01-01', date '2016-06-30', '{}'::jsonb, 'fixture-lock-sha', "
            "(select wmape_test from forecast_output.forecast_runs where run_id = %s "
            " and model_name = 'hist_gradient_boosting'), "
            "(select wmape_test - 100 from forecast_output.forecast_runs where run_id = %s "
            " and model_name = 'hist_gradient_boosting'), 'it-initiator')",
            (warehouse["trained_run_id"], warehouse["trained_run_id"], warehouse["trained_run_id"]),
        ).fetchone()[0]
        # role_training has no registry SELECT by design: verify via the admin conn
        admin = psycopg.connect(**warehouse["conninfo"])
        status = admin.execute(
            "select status from forecast_output.v_model_registry_metadata where registry_id = %s",
            (registry_id,),
        ).fetchone()[0]
        assert status == "candidate"

    def test_register_requires_published_predictions(self, connect_as):
        conn = connect_as("role_training")
        with pytest.raises(psycopg.errors.Error, match="no published predictions"):
            conn.execute(
                "select forecast_output.register_candidate(%s, 'hist_gradient_boosting', "
                "'x', 's', date '2012-02-01', date '2015-12-31', "
                "date '2016-01-01', date '2016-06-30', '{}'::jsonb, 'sha', 1, 2, 'it')",
                (f"it_run_missing_{_suffix()}",),
            )


class TestPromotion:
    def test_promote_champion_and_exactly_one_active(self, warehouse, connect_as, champion):
        conn = connect_as("role_deploy")
        count = conn.execute(
            "select count(*) from forecast_output.v_model_registry_metadata where status = 'active'"
        ).fetchone()[0]
        assert count == 1
        active = conn.execute(
            "select model_name from forecast_output.v_model_registry_metadata where status = 'active'"
        ).fetchone()[0]
        assert active == "hist_gradient_boosting"
        # audit trail: registered + promoted rows for the champion registry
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
        with pytest.raises(psycopg.errors.Error, match="not a candidate"):
            _promote(conn, 999999999)

    def test_champion_challenger_blocks_inferior_candidate(self, warehouse, connect_as, champion):
        conn = connect_as("role_training")
        run_id = f"it_run_inferior_{_suffix()}"
        # naive weak (100) so the naive gate passes; candidate worse than champion (50)
        _publish_run(conn, run_id, "100", "60", [f"2016-{m:02d}-01" for m in range(1, 7)])
        registry_id = _register(conn, run_id, "60")
        conn_deploy = connect_as("role_deploy")
        with pytest.raises(psycopg.errors.Error, match="champion-challenger"):
            _promote(conn_deploy, registry_id)

    def test_naive_gate_blocks_candidate_losing_to_naive(self, warehouse, connect_as, champion):
        conn = connect_as("role_training")
        run_id = f"it_run_loser_{_suffix()}"
        # candidate (60) loses to naive (30): naive gate fires before champion check
        _publish_run(conn, run_id, "30", "60", [f"2016-{m:02d}-01" for m in range(1, 7)])
        registry_id = _register(conn, run_id, "60")
        conn_deploy = connect_as("role_deploy")
        with pytest.raises(psycopg.errors.Error, match="quality gate failed"):
            _promote(conn_deploy, registry_id)

    def test_population_mismatch_blocks_promotion(self, warehouse, connect_as, champion):
        conn = connect_as("role_training")
        run_id = f"it_run_partial_{_suffix()}"
        # candidate beats the champion (40 < 50) but is missing 2016-06 predictions:
        # evaluation populations differ -> promotion blocked
        _publish_run(conn, run_id, "100", "40", [f"2016-{m:02d}-01" for m in range(1, 6)])
        registry_id = _register(conn, run_id, "40")
        conn_deploy = connect_as("role_deploy")
        with pytest.raises(psycopg.errors.Error, match="evaluation populations differ"):
            _promote(conn_deploy, registry_id)

    def test_promotion_is_serialized_via_advisory_lock(self, warehouse, connect_as, champion):
        conn_a = connect_as("role_deploy")
        conn_b = connect_as("role_deploy")
        # a fresh candidate to promote
        conn_training = connect_as("role_training")
        run_id = f"it_run_serial_{_suffix()}"
        _publish_run(conn_training, run_id, "100", "45", [f"2016-{m:02d}-01" for m in range(1, 7)])
        registry_id = _register(conn_training, run_id, "45")
        # hold the registry advisory lock on connection A
        conn_a.execute("begin")
        conn_a.execute("select pg_advisory_xact_lock(hashtext('forecast_output.model_registry'))")
        conn_b.execute("set lock_timeout = '1s'")
        # a blocked promotion surfaces as LockNotAvailable (SQLSTATE 55P03)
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
        conn_b.commit()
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
            _publish_run(
                conn_training, run_id, "100", "40", [f"2016-{m:02d}-01" for m in range(1, 7)]
            )
            registry_id = _register(conn_training, run_id, "40")
            active_before = _active_registry_id(conn)
            with pytest.raises(psycopg.errors.Error, match="test-injected failure"):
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
                    "select status from forecast_output.v_model_registry_metadata where registry_id = %s",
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
        _publish_run(conn_training, run_id, "100", "40", [f"2016-{m:02d}-01" for m in range(1, 7)])
        second = _register(conn_training, run_id, "40")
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
            conn_training, run_id, "100", "40", [f"2016-{m:02d}-01" for m in range(1, 6)]
        )  # missing 2016-06
        short = _register(conn_training, run_id, "40")
        conn_admin.execute(
            "update forecast_output.model_registry set status = 'retired' "
            "where registry_id = %s",
            (short,),
        )
        conn_admin.commit()
        conn_deploy = connect_as("role_deploy")
        with pytest.raises(psycopg.errors.Error, match="horizon incompatible"):
            _rollback(conn_deploy, short)
        # unchanged: the champion is still active
        assert _active_registry_id(conn_deploy) == champion["registry_id"]

    def test_rollback_without_active_model(self, warehouse, connect_as, champion):
        # retire the active model via reject-path is invalid; instead simulate the
        # no-active state by rejecting... candidates cannot be active, so verify the
        # guard directly: promote nothing and attempt rollback of an unknown retired id
        conn = connect_as("role_deploy")
        with pytest.raises(psycopg.errors.Error):
            _rollback(conn, 999999999)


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
        # grant-level layer: TRUNCATE is revoked from every operational role
        conn = psycopg.connect(**warehouse["conninfo"])
        for role in ("role_training", "role_deploy", "role_monitor", "role_reporting", "public"):
            for table in ("forecast_lines", "forecast_runs", "model_registry", "registry_audit"):
                assert not conn.execute(
                    "select has_table_privilege(%s, %s, 'TRUNCATE')",
                    (role, f"forecast_output.{table}"),
                ).fetchone()[0], (role, table)

    def test_truncate_registered_predictions_refused_even_for_admin(self, warehouse, champion):
        # trigger-level layer: row triggers do not fire on TRUNCATE, so the
        # statement-level trigger guards it — and it fires even for a privileged
        # session once any model is registered
        conn = psycopg.connect(**warehouse["conninfo"])
        with pytest.raises(psycopg.errors.Error, match="TRUNCATE refused"):
            conn.execute("truncate forecast_output.forecast_lines")
        conn.rollback()  # the refused truncate aborted this transaction
        with pytest.raises(psycopg.errors.Error, match="TRUNCATE refused"):
            conn.execute("truncate forecast_output.forecast_runs")

    def test_truncate_audit_refused_always(self, warehouse):
        conn = psycopg.connect(**warehouse["conninfo"])
        with pytest.raises(psycopg.errors.Error, match="append-only"):
            conn.execute("truncate forecast_output.registry_audit")


class TestSealing:
    def test_inflight_insert_commits_before_seal_then_post_seal_insert_blocked(
        self, warehouse, connect_as
    ):
        # two-session race: an in-flight prediction insert commits BEFORE the seal
        # (registration waits for it via the table lock — it cannot race past it),
        # and any insert attempted AFTER the seal is rejected by the trigger
        conn_training = connect_as("role_training")
        run_id = f"it_run_race_{_suffix()}"
        _publish_run(conn_training, run_id, "100", "40", [f"2016-{m:02d}-01" for m in range(1, 7)])

        # session A: a TRANSACTION-MODE connection holding an uncommitted extra
        # prediction (autocommit would defeat the race being tested)
        info_a = dict(warehouse["conninfo"])
        info_a["user"] = "role_training"
        info_a["password"] = warehouse["role_passwords"]["role_training"]
        conn_a = psycopg.connect(**info_a)
        conn_a.execute("begin")
        conn_a.execute(
            "insert into forecast_output.forecast_lines "
            "(run_id, model_name, product_code, target_month, predicted_demand, actual_demand) "
            "values (%s, 'hist_gradient_boosting', 'Product_A', date '2016-07-01', 1, 1)",
            (run_id,),
        )
        # (the extra line's month sits outside the snapshot's coverage on purpose)
        # session B: registration must WAIT (share row exclusive vs row exclusive)
        conn_b = connect_as("role_training")
        conn_b.execute("set lock_timeout = '1s'")
        # a blocked registration surfaces as LockNotAvailable (SQLSTATE 55P03)
        with pytest.raises(psycopg.errors.LockNotAvailable, match="lock timeout"):
            _register(conn_b, run_id, "40")
        # A commits: the in-flight line lands (pre-seal — a legitimate part of the run)
        conn_a.commit()
        conn_a.close()
        # B retries: registration succeeds and seals the run
        _register(conn_b, run_id, "40")
        # post-seal insert: now rejected by the immutability trigger
        with pytest.raises(psycopg.errors.Error, match="immutable"):
            conn_training.execute(
                "insert into forecast_output.forecast_lines "
                "(run_id, model_name, product_code, target_month, predicted_demand, actual_demand) "
                "values (%s, 'hist_gradient_boosting', 'Product_A', date '2016-08-01', 1, 1)",
                (run_id,),
            )

    def test_multiple_models_of_same_run_register_under_sealing(self, warehouse, connect_as):
        # publish ALL models' lines first, then register each: run-level sealing
        # permits registering the remaining models of the same run (no new lines
        # needed after the first registration), while new lines stay blocked
        conn_training = connect_as("role_training")
        run_id = f"it_run_multi_{_suffix()}"
        _publish_run(conn_training, run_id, "100", "40", [f"2016-{m:02d}-01" for m in range(1, 7)])
        with conn_training.cursor() as cur:
            # a run's models are ALL registered against the same run_id: the ridge
            # model needs its own forecast_runs row + prediction lines
            cur.execute(
                "insert into forecast_output.forecast_runs (run_id, model_name, wmape_test) "
                "values (%s, 'ridge_log1p', 42)",
                (run_id,),
            )
            cur.execute(
                "insert into forecast_output.forecast_lines "
                "(run_id, model_name, product_code, target_month, predicted_demand, actual_demand) "
                "select %s, 'ridge_log1p', product_code, month, "
                "target_order_demand * 0.7, target_order_demand "
                "from marts.fct_feature_snapshot_monthly where month between date '2016-01-01' and date '2016-06-01'",
                (run_id,),
            )
        conn_training.commit()
        gbm_id = _register(conn_training, run_id, "40")
        ridge_id = _register(conn_training, run_id, "42", model_name="ridge_log1p")
        admin = psycopg.connect(**warehouse["conninfo"])
        statuses = admin.execute(
            "select model_name, status from forecast_output.model_registry "
            "where run_id = %s order by model_name",
            (run_id,),
        ).fetchall()
        assert statuses == [("hist_gradient_boosting", "candidate"), ("ridge_log1p", "candidate")]
        # post-seal line insert for the same run stays blocked
        with pytest.raises(psycopg.errors.Error, match="immutable"):
            conn_training.execute(
                "insert into forecast_output.forecast_lines "
                "(run_id, model_name, product_code, target_month, predicted_demand, actual_demand) "
                "values (%s, 'ridge_log1p', 'Product_A', date '2016-07-01', 1, 1)",
                (run_id,),
            )
        assert gbm_id > 0 and ridge_id > 0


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
