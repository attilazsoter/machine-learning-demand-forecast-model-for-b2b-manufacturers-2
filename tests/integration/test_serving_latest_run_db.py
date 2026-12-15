"""Database-level tests for the 8.2c latest-published-run serving mechanism.

Isolation model: published and registered training runs are IMMUTABLE
(database-enforced), so the serving scenarios - which publish additional runs
and rebuild the marts - run against a dedicated disposable database
(`serving_warehouse`), never against the shared session warehouse. Every test
that asserts a served run either uses the fixture's base state or publishes its
own run first and references explicit run ids, so no test depends on execution
order. No immutability protection is weakened and no cleanup bypass exists."""

import psycopg
import pytest

from demand_forecast import train

pytestmark = pytest.mark.usefixtures("serving_warehouse")

FORECAST_MART_COLUMNS = [
    ("run_id", "text"),
    ("model_name", "text"),
    ("product_code", "text"),
    ("product_category", "text"),
    ("month", "date"),
    ("predicted_demand", "numeric"),
    ("actual_demand", "numeric"),
]
ACCURACY_MART_COLUMNS = [
    ("run_id", "text"),
    ("model_name", "text"),
    ("product_code", "text"),
    ("product_category", "text"),
    ("month", "date"),
    ("actual_demand", "numeric"),
    ("predicted_demand", "numeric"),
    ("error", "numeric"),
    ("abs_error", "numeric"),
    ("abs_pct_error", "numeric"),
]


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


def _publish_run(serving, initiated_by="it-serving"):
    """Drive the real train.py publication path against the serving database."""
    conn = _connect_role(serving, "role_training")
    snapshot = train.load_snapshot(conn)
    scored, is_train, predictions, models = train.fit_models(snapshot)
    periods = train.split_periods(snapshot)
    provenance = train.capture_provenance(snapshot)
    train.require_clean_tree(provenance, allow_dirty=True)  # dev tree is dirty
    run_id = train.new_run_id()
    runs, lines = train.build_run_frames(scored, is_train, predictions, run_id)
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


def _served_run_ids(serving, mart):
    admin = _admin(serving)
    rows = admin.execute(f"select distinct run_id from marts.{mart}").fetchall()
    admin.close()
    return {r[0] for r in rows}


def _mart_count(serving, mart):
    admin = _admin(serving)
    count = admin.execute(f"select count(*) from marts.{mart}").fetchone()[0]
    admin.close()
    return count


def _selector_relkind(serving):
    admin = _admin(serving)
    kind = admin.execute(
        "select c.relkind from pg_class c join pg_namespace n on n.oid = c.relnamespace "
        "where n.nspname = 'intermediate' and c.relname = 'int_latest_published_run'"
    ).fetchone()[0]
    admin.close()
    return kind


def _selector_run_id(serving):
    admin = _admin(serving)
    row = admin.execute("select run_id from intermediate.int_latest_published_run").fetchone()
    admin.close()
    return None if row is None else row[0]


class TestSingleRunBackwardCompatibility:
    def test_marts_serve_one_run_matching_its_source_1to1(self, serving_warehouse):
        # the single-run backward-compatibility contract, stated order-independently:
        # whatever the current fixture state, the marts expose EXACTLY ONE
        # published run and that run is served 1:1 with its source rows (with the
        # fixture's fresh single-run state this is literally the original
        # backward-compatibility assertion; after other tests publish newer runs
        # it is the same invariant over the then-latest run)
        serving = serving_warehouse
        served = _served_run_ids(serving, "fct_forecast_monthly")
        assert len(served) == 1
        served_run = next(iter(served))
        admin = _admin(serving)
        source_count = admin.execute(
            "select count(*) from forecast_output.forecast_lines where run_id = %s",
            (served_run,),
        ).fetchone()[0]
        assert _mart_count(serving, "fct_forecast_monthly") == source_count
        # the accuracy chain serves the same single run
        assert _served_run_ids(serving, "fct_forecast_accuracy_monthly") == served
        admin.close()


class TestServingSemantics:
    def test_second_run_replaces_serving_without_double_counting(self, serving_warehouse):
        serving = serving_warehouse
        second = _publish_run(serving)
        serving["rebuild"]()
        assert _served_run_ids(serving, "fct_forecast_monthly") == {second["run_id"]}
        # no double-counting: the mart holds exactly the second run's rows
        assert _mart_count(serving, "fct_forecast_monthly") == second["lines"]
        admin = _admin(serving)
        per_model = dict(
            admin.execute(
                "select model_name, count(*) from forecast_output.forecast_lines "
                "where run_id = %s group by model_name",
                (second["run_id"],),
            ).fetchall()
        )
        served_per_model = dict(
            admin.execute(
                "select model_name, count(*) from marts.fct_forecast_monthly group by model_name"
            ).fetchall()
        )
        assert served_per_model == per_model
        # all three models - naive baseline included - are preserved in the run
        assert set(per_model) == {
            "seasonal_naive",
            "ridge_log1p",
            "hist_gradient_boosting",
        }
        admin.close()

    def test_selection_is_consistent_across_both_marts(self, serving_warehouse):
        serving = serving_warehouse
        published = _publish_run(serving)
        serving["rebuild"]()
        assert _served_run_ids(serving, "fct_forecast_monthly") == {published["run_id"]}
        assert _served_run_ids(serving, "fct_forecast_accuracy_monthly") == {published["run_id"]}
        assert _selector_run_id(serving) == published["run_id"]

    def test_deterministic_tie_break_on_identical_trained_at(self, serving_warehouse):
        serving = serving_warehouse
        published = _publish_run(serving)
        serving["rebuild"]()
        assert _served_run_ids(serving, "fct_forecast_monthly") == {published["run_id"]}

        # an UNREGISTERED legacy-style run sharing the exact trained_at timestamp:
        # the tie must break deterministically to the greatest run_id. Its rows
        # clone the published run's (real) predictions so the warehouse's quality
        # gates - window coverage, naive alignment, composite uniqueness - hold
        tie_run_id = "run_zzzzzzzz_tie_" + "0" * 8  # sorts after any timestamped run id
        admin = _admin(serving)
        admin.execute(
            "insert into forecast_output.forecast_runs "
            "(run_id, model_name, trained_at, params, wmape_train, wmape_test, "
            "n_train_rows, n_test_rows) "
            "select %s, model_name, trained_at, params, wmape_train, wmape_test, "
            "n_train_rows, n_test_rows "
            "from forecast_output.forecast_runs where run_id = %s",
            (tie_run_id, published["run_id"]),
        )
        admin.execute(
            "insert into forecast_output.forecast_lines "
            "(run_id, model_name, product_code, target_month, predicted_demand, actual_demand) "
            "select %s, model_name, product_code, target_month, predicted_demand, actual_demand "
            "from forecast_output.forecast_lines where run_id = %s",
            (tie_run_id, published["run_id"]),
        )
        admin.close()
        serving["rebuild"]()
        # deterministic, NOT chronological: the random suffix ordering is
        # documented - here the tie run id sorts last by construction
        assert _served_run_ids(serving, "fct_forecast_monthly") == {tie_run_id}
        assert _selector_run_id(serving) == tie_run_id

    def test_publication_without_rebuild_leaves_marts_unchanged(self, serving_warehouse):
        serving = serving_warehouse
        before_ids = _served_run_ids(serving, "fct_forecast_monthly")
        before_count = _mart_count(serving, "fct_forecast_monthly")
        # a newer publication lands but NO rebuild happens
        newer = _publish_run(serving)
        assert newer["run_id"] not in before_ids
        assert _served_run_ids(serving, "fct_forecast_monthly") == before_ids
        assert _mart_count(serving, "fct_forecast_monthly") == before_count
        # the frozen selector still names the previously selected run
        assert _selector_run_id(serving) in before_ids

    def test_coordinated_rebuild_exposes_newly_selected_run(self, serving_warehouse):
        serving = serving_warehouse
        newer = _publish_run(serving)
        serving["rebuild"]()
        assert _served_run_ids(serving, "fct_forecast_monthly") == {newer["run_id"]}
        assert _served_run_ids(serving, "fct_forecast_accuracy_monthly") == {newer["run_id"]}
        assert _mart_count(serving, "fct_forecast_accuracy_monthly") > 0

    def test_selector_is_stable_across_repeated_rebuilds(self, serving_warehouse):
        serving = serving_warehouse
        first = _selector_run_id(serving)
        serving["rebuild"]()
        second = _selector_run_id(serving)
        serving["rebuild"]()
        assert first is not None
        assert first == second == _selector_run_id(serving)

    def test_selector_is_materialized_as_a_table(self, serving_warehouse):
        # the freeze property depends on the selector being a TABLE: a run
        # published after materialization cannot change what a rebuild's
        # downstream marts consume
        assert _selector_relkind(serving_warehouse) == "r"

    def test_failed_publication_never_becomes_visible(self, serving_warehouse):
        serving = serving_warehouse
        before_ids = _served_run_ids(serving, "fct_forecast_monthly")
        # refuse a publication via the owner-controlled admission cap
        admin = _admin(serving)
        admin.execute(
            "update forecast_output.registry_config "
            "set value = to_jsonb(1000::bigint), updated_by = 'it' "
            "where key = 'storage_admission_cap_bytes'"
        )
        admin.commit()
        conn = _connect_role(serving, "role_training")
        with pytest.raises(psycopg.errors.RaiseException, match="storage admission refused"):
            _publish_run(serving)
        conn.close()
        admin.execute(
            "update forecast_output.registry_config "
            "set value = to_jsonb(419430400::bigint), updated_by = 'it' "
            "where key = 'storage_admission_cap_bytes'"
        )
        admin.commit()
        admin.close()
        # rebuild: the failed run is absent everywhere; the previous run still serves
        serving["rebuild"]()
        assert _served_run_ids(serving, "fct_forecast_monthly") == before_ids

    def test_historical_runs_preserved_in_forecast_output(self, serving_warehouse):
        serving = serving_warehouse
        _publish_run(serving)
        third = _publish_run(serving)
        serving["rebuild"]()
        admin = _admin(serving)
        source_runs = {
            r[0]
            for r in admin.execute(
                "select distinct run_id from forecast_output.forecast_lines"
            ).fetchall()
        }
        admin.close()
        # the marts serve ONE run; the source keeps every published run
        assert len(_served_run_ids(serving, "fct_forecast_monthly")) == 1
        assert {serving["trained_run_id"], third["run_id"]} <= source_runs
        assert len(source_runs) >= 3


class TestServingContractPreservation:
    def test_power_bi_facing_columns_types_and_grain_preserved(self, serving_warehouse):
        serving = serving_warehouse
        admin = _admin(serving)
        for mart, expected in (
            ("fct_forecast_monthly", FORECAST_MART_COLUMNS),
            ("fct_forecast_accuracy_monthly", ACCURACY_MART_COLUMNS),
        ):
            columns = admin.execute(
                "select column_name, data_type from information_schema.columns "
                "where table_schema = 'marts' and table_name = %s "
                "order by ordinal_position",
                (mart,),
            ).fetchall()
            assert columns == expected, mart
        # grain uniqueness: one row per (run, model, product, month)
        duplicates = admin.execute(
            "select count(*) from ("
            "select run_id, model_name, product_code, month, count(*) n "
            "from marts.fct_forecast_monthly group by 1,2,3,4 having count(*) > 1"
            ") d"
        ).fetchone()[0]
        assert duplicates == 0
        admin.close()


class TestEmptyPublicationState:
    def test_marts_build_empty_before_any_training(self, empty_warehouse):
        admin = psycopg.connect(**empty_warehouse["conninfo"])
        assert (
            admin.execute("select count(*) from intermediate.int_latest_published_run").fetchone()[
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
