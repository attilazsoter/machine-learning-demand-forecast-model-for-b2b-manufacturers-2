"""Step 8.3 serving tests: registry-gated production and comparative reporting.

Isolation model: published and registered training runs are IMMUTABLE, the
registry admits at most ONE active model, and deterministic same-data fits make
second promotions tie (the quality gates correctly refuse ties). The suites are
therefore structured to be genuinely order-independent:

- `unpromoted_warehouse`: a dedicated database frozen in the no-active state
  (one published, never-registered harness run) - every "publication is not
  deployment" assertion runs here and nothing ever promotes;
- `serving_warehouse`: the ONE promotion/switch/rollback lifecycle as a single
  self-contained test (atomic, order-independent by construction);
- `empty_warehouse`: the pre-training build state.

No test depends on execution order; no immutability protection is weakened.
The same-run model switch uses an owner-inserted synthetic candidate with a
better declared WMAPE because deterministic fits on the fixed fixture snapshot
produce identical metrics - the serving mechanism follows the REGISTRY
identity, which is exactly the behavior under test."""

import psycopg
import pytest

from demand_forecast import train

pytestmark = pytest.mark.usefixtures("serving_warehouse")

PRODUCTION_MART_COLUMNS = [
    ("run_id", "text"),
    ("model_name", "text"),
    ("product_code", "text"),
    ("product_category", "text"),
    ("month", "date"),
    ("predicted_demand", "numeric"),
    ("actual_demand", "numeric"),
]
ALL_MODELS = {"seasonal_naive", "ridge_log1p", "hist_gradient_boosting"}


def _connect_role(serving, role):
    info = dict(serving["conninfo"])
    info["user"] = role
    info["password"] = serving["role_passwords"][role]
    conn = psycopg.connect(**info)
    conn.autocommit = True
    return conn


def _admin(serving):
    conn = psycopg.connect(**serving["conninfo"])
    conn.autocommit = True
    return conn


def _publish_run(
    serving,
    provenance=None,
    initiated_by="it-serving",
    declared_metrics=None,
    tamper=None,
    periods_override=None,
):
    """Drive the real train.py publication path against the serving database.

    declared_metrics: optional {model_name: wmape} overrides for the DECLARED
    per-model metrics, established BEFORE publication (the registry row is born
    with them; nothing is mutated afterwards). tamper: an optional callable
    applied to the prediction-lines frame before staging (integrity-refusal
    scenarios). periods_override: deliberately wrong evaluation windows."""
    conn = _connect_role(serving, "role_training")
    snapshot = train.load_snapshot(conn)
    scored, is_train, predictions, models = train.fit_models(snapshot)
    periods = periods_override or train.split_periods(snapshot)
    if provenance is None:
        provenance = train.capture_provenance(snapshot)
    train.require_clean_tree(provenance, allow_dirty=True)
    run_id = train.new_run_id()
    runs, lines = train.build_run_frames(scored, is_train, predictions, run_id)
    if declared_metrics is not None:
        runs.loc[:, "wmape_test"] = (
            runs["model_name"].map(declared_metrics).fillna(runs["wmape_test"])
        )
    if tamper is not None:
        lines = tamper(lines.copy())
    artifacts = [
        train.artifact_envelope(run_id, "ridge_log1p", models["ridge_log1p"], train.FEATURES),
        train.artifact_envelope(
            run_id, "hist_gradient_boosting", models["hist_gradient_boosting"], train.FEATURES
        ),
    ]
    train.publish_training_results(
        conn, runs, lines, artifacts, provenance, periods, initiated_by=initiated_by
    )
    return {"run_id": run_id, "lines": len(lines)}


def _registry_id(serving, run_id, model_name):
    admin = _admin(serving)
    registry_id = admin.execute(
        "select registry_id from forecast_output.v_model_registry_metadata "
        "where run_id = %s and model_name = %s",
        (run_id, model_name),
    ).fetchone()[0]
    admin.close()
    return registry_id


def _promote(serving, registry_id):
    conn = _connect_role(serving, "role_deploy")
    out = conn.execute(
        "select forecast_output.promote_candidate(%s, 'it', 'it', now(), 1.0)",
        (registry_id,),
    ).fetchone()[0]
    conn.close()
    return out


def _rollback(serving, registry_id):
    conn = _connect_role(serving, "role_deploy")
    out = conn.execute(
        "select forecast_output.rollback_model(%s, 'it', 'it')", (registry_id,)
    ).fetchone()[0]
    conn.close()
    return out


def _production_identity(serving):
    admin = _admin(serving)
    rows = admin.execute(
        "select distinct run_id, model_name from marts.fct_production_forecast_monthly"
    ).fetchall()
    admin.close()
    return {(r[0], r[1]) for r in rows}


def _production_count(serving):
    admin = _admin(serving)
    count = admin.execute("select count(*) from marts.fct_production_forecast_monthly").fetchone()[
        0
    ]
    admin.close()
    return count


def _served_run_ids(serving, mart):
    admin = _admin(serving)
    rows = admin.execute(f"select distinct run_id from marts.{mart}").fetchall()
    admin.close()
    return {r[0] for r in rows}


def _comparative_models(serving):
    admin = _admin(serving)
    rows = admin.execute("select distinct model_name from marts.fct_forecast_monthly").fetchall()
    admin.close()
    return {r[0] for r in rows}


def _active_identity(serving):
    admin = _admin(serving)
    row = admin.execute(
        "select run_id, model_name from forecast_output.model_registry where status = 'active'"
    ).fetchone()
    admin.close()
    return None if row is None else (row[0], row[1])


def _selector_identity(serving):
    admin = _admin(serving)
    row = admin.execute(
        "select run_id, model_name from intermediate.int_active_model_run"
    ).fetchone()
    admin.close()
    return None if row is None else (row[0], row[1])


def _assert_production_matches(serving, run_id, model_name):
    """Row-level numerical equivalence: the production mart contains exactly the
    active model's rows of the comparative forecast mart, at the same business
    grain, with identical predicted and actual values - and nothing else."""
    admin = _admin(serving)
    mismatched = admin.execute(
        "select count(*) from marts.fct_production_forecast_monthly p "
        "join marts.fct_forecast_monthly f "
        "  on f.run_id = p.run_id and f.model_name = p.model_name "
        " and f.product_code = p.product_code and f.month = p.month "
        "where f.predicted_demand <> p.predicted_demand "
        "   or f.actual_demand <> p.actual_demand",
    ).fetchone()[0]
    missing = admin.execute(
        "select count(*) from marts.fct_forecast_monthly f "
        "where f.run_id = %s and f.model_name = %s "
        "and not exists ("
        "  select 1 from marts.fct_production_forecast_monthly p "
        "  where p.run_id = f.run_id and p.model_name = f.model_name "
        "    and p.product_code = f.product_code and p.month = f.month)",
        (run_id, model_name),
    ).fetchone()[0]
    extra = admin.execute(
        "select count(*) from marts.fct_production_forecast_monthly "
        "where run_id = %s and model_name <> %s",
        (run_id, model_name),
    ).fetchone()[0]
    admin.close()
    assert mismatched == 0 and missing == 0 and extra == 0


class TestNoActiveModel:
    """The permanent no-active state (unpromoted_warehouse): publication is not
    deployment, and nothing here ever promotes - order-independent by design."""

    def test_published_but_unpromoted_serving_is_empty(self, unpromoted_warehouse):
        serving = unpromoted_warehouse
        # a published run exists in the immutable source...
        admin = _admin(serving)
        published = admin.execute("select count(*) from forecast_output.forecast_lines").fetchone()[
            0
        ]
        admin.close()
        assert published > 0
        # ...but with no active model the serving surfaces are EMPTY - no
        # fallback to the latest published run or to any candidate
        assert _active_identity(serving) is None
        assert _selector_identity(serving) is None
        assert _production_identity(serving) == set()
        assert _production_count(serving) == 0
        assert _served_run_ids(serving, "fct_forecast_monthly") == set()
        assert _served_run_ids(serving, "fct_forecast_accuracy_monthly") == set()

    def test_newer_candidate_publication_keeps_serving_empty(self, unpromoted_warehouse):
        serving = unpromoted_warehouse
        _publish_run(serving)  # a newer candidate, never promoted
        serving["rebuild"]()
        assert _active_identity(serving) is None
        assert _production_identity(serving) == set()
        assert _served_run_ids(serving, "fct_forecast_monthly") == set()
        assert _served_run_ids(serving, "fct_forecast_accuracy_monthly") == set()

    def test_monitoring_surfaces_empty_without_active_model(self, unpromoted_warehouse):
        serving = unpromoted_warehouse
        assert _production_identity(serving) == set()
        admin = _admin(serving)
        assert admin.execute("select count(*) from marts.rpt_model_monitoring").fetchone()[0] == 0
        assert (
            admin.execute(
                "select count(*) from marts.rpt_registry_state where status = 'active'"
            ).fetchone()[0]
            == 0
        )
        admin.close()

    def test_degradation_flag_threshold_boundary(self, boundary_warehouse):
        # the degradation flag in BOTH directions at the EXACT documented
        # boundary (cumulative served WMAPE > training WMAPE x 1.25), using the
        # owner-side registry metric adjustment on an otherwise untouched,
        # immutable published run - the monitoring surface reads the registry's
        # authoritative stored metric, so this exercises the flag's own logic
        serving = boundary_warehouse
        handle = _publish_run(serving, provenance=serving["clean_provenance"])
        _promote(serving, _registry_id(serving, handle["run_id"], "hist_gradient_boosting"))
        serving["rebuild"]()
        admin = _admin(serving)
        served = float(
            admin.execute(
                "select served_wmape_to_date from marts.rpt_model_monitoring limit 1"
            ).fetchone()[0]
        )
        registry_id = _registry_id(serving, handle["run_id"], "hist_gradient_boosting")

        # at the exact boundary (served == training x 1.25): strictly-greater
        # comparison -> NOT degraded
        boundary = served / 1.25
        admin.execute(
            "update forecast_output.model_registry set wmape_test = %s where registry_id = %s",
            (boundary, registry_id),
        )
        serving["rebuild"]()
        flag = admin.execute(
            "select degradation_flag from marts.rpt_model_monitoring limit 1"
        ).fetchone()[0]
        assert flag is False

        # a hair beyond the boundary: degraded
        admin.execute(
            "update forecast_output.model_registry set wmape_test = %s where registry_id = %s",
            (boundary * 0.999, registry_id),
        )
        serving["rebuild"]()
        flag = admin.execute(
            "select degradation_flag from marts.rpt_model_monitoring limit 1"
        ).fetchone()[0]
        assert flag is True
        admin.close()

    def test_reporting_role_denials(self, unpromoted_warehouse):
        serving = unpromoted_warehouse
        conn = _connect_role(serving, "role_reporting")
        for relation in (
            "forecast_output.model_registry",
            "forecast_output.model_artifacts",
            "forecast_output.v_model_registry_metadata",
            "forecast_output.forecast_lines",
            "publication_staging.lines",
        ):
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                conn.execute(f"select * from {relation}")
        conn.close()

    def test_production_mart_schema(self, unpromoted_warehouse):
        serving = unpromoted_warehouse
        admin = _admin(serving)
        columns = admin.execute(
            "select column_name, data_type from information_schema.columns "
            "where table_schema = 'marts' and table_name = 'fct_production_forecast_monthly' "
            "order by ordinal_position"
        ).fetchall()
        admin.close()
        assert columns == PRODUCTION_MART_COLUMNS


class TestDeploymentLifecycle:
    def test_promote_switch_and_revert_within_one_run(self, serving_warehouse):
        serving = serving_warehouse
        # the publication declares the sibling ridge BETTER than
        # hist_gradient_boosting BEFORE publication, with SELF-CONSISTENT
        # synthetic predictions: ridge's stored predictions equal the trusted
        # actuals, so its recomputed WMAPE is exactly its declared 0.0 - the
        # registry row is born with its metric and nothing is mutated after
        # registration (deterministic same-data fits produce identical real
        # metrics, so a genuinely better model cannot be fitted on this fixture)
        handle = _publish_run(
            serving,
            provenance=serving["clean_provenance"],
            declared_metrics={"ridge_log1p": 0.0},
            tamper=lambda lines: lines.assign(
                predicted_demand=lines["predicted_demand"].where(
                    lines["model_name"] != "ridge_log1p", lines["actual_demand"]
                )
            ),
        )
        run_id = handle["run_id"]

        # phase 1: rebuild before any promotion - serving is empty
        serving["rebuild"]()
        assert _active_identity(serving) is None
        assert _production_identity(serving) == set()
        assert _served_run_ids(serving, "fct_forecast_monthly") == set()

        # phase 2: promotion -> registry activation happens immediately, but the
        # materialized reporting tables change only at the coordinated rebuild
        gbm_id = _registry_id(serving, run_id, "hist_gradient_boosting")
        _promote(serving, gbm_id)
        assert _active_identity(serving) == (run_id, "hist_gradient_boosting")
        assert _production_identity(serving) == set()  # promotion WITHOUT rebuild
        assert _served_run_ids(serving, "fct_forecast_monthly") == set()
        serving["rebuild"]()
        assert _selector_identity(serving) == (run_id, "hist_gradient_boosting")
        assert _production_identity(serving) == {(run_id, "hist_gradient_boosting")}
        assert _served_run_ids(serving, "fct_forecast_monthly") == {run_id}
        assert _comparative_models(serving) == ALL_MODELS
        assert _served_run_ids(serving, "fct_forecast_accuracy_monthly") == {run_id}
        # repeated-rebuild stability: the frozen selection does not drift
        serving["rebuild"]()
        assert _selector_identity(serving) == (run_id, "hist_gradient_boosting")
        # the mart-level wmape invariant: the served active run's accuracy-mart
        # aggregate equals its published metric (the misalignment-bug detector,
        # now expressed against the registry-gated serving surface). Scoped to
        # the genuinely-metric'd model; the deliberately overridden sibling's
        # divergence is asserted separately below.
        admin = _admin(serving)
        rows = admin.execute(
            """
            select runs.model_name, runs.wmape_test,
                   100.0 * sum(acc.abs_error) / sum(acc.actual_demand) as mart_wmape
            from forecast_output.forecast_runs runs
            join marts.fct_forecast_accuracy_monthly acc
              on acc.run_id = runs.run_id and acc.model_name = runs.model_name
            where runs.run_id = %s and runs.model_name = 'hist_gradient_boosting'
              and acc.month between date '2016-01-01' and date '2016-06-01'
            group by 1, 2
            """,
            (run_id,),
        ).fetchall()
        assert len(rows) == 1
        for model_name, reported, mart in rows:
            assert abs(float(mart) - float(reported)) < 0.01, model_name
        # the synthetic sibling is SELF-CONSISTENT: its declared registry metric
        # equals the WMAPE recomputed from its actual stored predictions (0.0 -
        # the trusted actuals validation would refuse anything else)
        declared, recomputed = admin.execute(
            """
            select r.wmape_test,
                   100.0 * sum(acc.abs_error) / sum(acc.actual_demand)
            from forecast_output.model_registry r
            join marts.fct_forecast_accuracy_monthly acc
              on acc.run_id = r.run_id and acc.model_name = r.model_name
            where r.run_id = %s and r.model_name = 'ridge_log1p'
              and acc.month between date '2016-01-01' and date '2016-06-01'
            group by 1
            """,
            (run_id,),
        ).fetchone()
        assert float(declared) == 0.0
        assert float(recomputed) == 0.0
        admin.close()
        # numerical row-level equivalence at the business grain
        _assert_production_matches(serving, run_id, "hist_gradient_boosting")
        # the reporting role reads the production surface (positive access)
        conn_reporting = _connect_role(serving, "role_reporting")
        assert (
            conn_reporting.execute(
                "select count(*) from marts.fct_production_forecast_monthly"
            ).fetchone()[0]
            > 0
        )
        conn_reporting.close()

        # phase 3: SAME-RUN SWITCH - the self-consistent sibling (declared and
        # recomputed WMAPE 0.0) beats the active champion per the
        # champion-challenger gate; production flips to the sibling while run_id
        # stays constant (the switch is by model identity, not by run)
        ridge_id = _registry_id(serving, run_id, "ridge_log1p")
        _promote(serving, ridge_id)
        serving["rebuild"]()
        assert _production_identity(serving) == {(run_id, "ridge_log1p")}
        assert _active_identity(serving) == (run_id, "ridge_log1p")
        _assert_production_matches(serving, run_id, "ridge_log1p")

        # phase 4: ROLLBACK reverts production to the previously approved model
        result = _rollback(serving, gbm_id)
        assert "rolled back" in result
        serving["rebuild"]()
        assert _production_identity(serving) == {(run_id, "hist_gradient_boosting")}
        assert _active_identity(serving) == (run_id, "hist_gradient_boosting")
        _assert_production_matches(serving, run_id, "hist_gradient_boosting")

        # phase 5: the monitoring and registry-state surfaces reflect the
        # controlled retraining lifecycle end to end (Step 8.4); the coordinated
        # rebuild includes the registry-state mart (it hangs off the registry
        # metadata staging, not off the active-identity selector)
        serving["rebuild"]("int_active_model_run+ rpt_registry_state")
        admin = _admin(serving)
        monitoring = admin.execute(
            "select month, served_wmape_to_date, training_wmape, degradation_flag "
            "from marts.rpt_model_monitoring order by month"
        ).fetchall()
        assert len(monitoring) > 0
        # the served WMAPE-to-date equals the active model's accuracy-mart
        # aggregate over ALL its served months (train + test)...
        expected_served = admin.execute(
            "select 100.0 * sum(abs_error) / sum(actual_demand) "
            "from marts.fct_forecast_accuracy_monthly "
            "where run_id = %s and model_name = 'hist_gradient_boosting'",
            (run_id,),
        ).fetchone()[0]
        # ...and the training WMAPE equals the registry's authoritative stored
        # test-window metric
        expected_training = admin.execute(
            "select wmape_test from forecast_output.model_registry "
            "where run_id = %s and model_name = 'hist_gradient_boosting'",
            (run_id,),
        ).fetchone()[0]
        for month, served, training, flag in monitoring:
            assert abs(float(served) - float(expected_served)) < 0.01, month
            assert abs(float(training) - float(expected_training)) < 0.01, month
            # the degradation flag matches its documented definition
            assert flag is (float(expected_served) > float(expected_training) * 1.25), month
        registry_state = dict(
            admin.execute(
                "select model_name, status from marts.rpt_registry_state where run_id = %s",
                (run_id,),
            ).fetchall()
        )
        assert registry_state == {
            "hist_gradient_boosting": "active",
            "ridge_log1p": "retired",
        }
        admin.close()


class TestEmptyPublicationState:
    def test_marts_build_empty_before_any_training(self, empty_warehouse):
        admin = psycopg.connect(**empty_warehouse["conninfo"])
        assert (
            admin.execute("select count(*) from intermediate.int_active_model_run").fetchone()[0]
            == 0
        )
        assert (
            admin.execute("select count(*) from marts.fct_production_forecast_monthly").fetchone()[
                0
            ]
            == 0
        )
        assert admin.execute("select count(*) from marts.fct_forecast_monthly").fetchone()[0] == 0
        assert (
            admin.execute("select count(*) from marts.fct_forecast_accuracy_monthly").fetchone()[0]
            == 0
        )
        admin.close()
