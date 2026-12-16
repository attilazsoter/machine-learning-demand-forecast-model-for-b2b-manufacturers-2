"""dbt-level integration tests: the real project runs end to end on the ephemeral
database with controlled fixtures, and golden expectations are asserted via SQL."""

import math
import os

import pandas as pd
import psycopg
import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("TEST_POSTGRES_URL"),
    reason="set TEST_POSTGRES_URL to run integration tests (ephemeral Postgres)",
)


class TestDemandPanel:
    def test_dense_panel_shape(self, warehouse):
        rows = (
            psycopg.connect(**warehouse["conninfo"])
            .execute("select count(*) from intermediate.int_demand_monthly")
            .fetchone()[0]
        )
        assert rows == warehouse["expected"]["demand_rows"]

    def test_returns_only_month_floors_to_zero(self, warehouse):
        # 2014-06 contains only a "(10)" return line: floored demand = 0, kept (not dropped)
        value = (
            psycopg.connect(**warehouse["conninfo"])
            .execute(
                "select total_demand from intermediate.int_demand_monthly "
                "where product_code = 'Product_A' and month = date '2014-06-01'"
            )
            .fetchone()[0]
        )
        assert value == 0

    def test_intermittent_product_is_zero_filled(self, warehouse):
        # Product_C stopped ordering after 2011-06: absent months are ZERO demand
        value = (
            psycopg.connect(**warehouse["conninfo"])
            .execute(
                "select total_demand from intermediate.int_demand_monthly "
                "where product_code = 'Product_C' and month = date '2013-01-01'"
            )
            .fetchone()[0]
        )
        assert value == 0


class TestFeatureSnapshot:
    def test_first_feature_month_is_2012_02(self, warehouse):
        # 2012-01 is dropped: its y-1 reference window would start in 2010-12
        first = (
            psycopg.connect(**warehouse["conninfo"])
            .execute("select min(month) from marts.fct_feature_snapshot_monthly")
            .fetchone()[0]
        )
        assert pd.Timestamp(first) == warehouse["expected"]["first_feature_month"]

    def test_split_distribution(self, warehouse):
        expected = warehouse["expected"]
        rows = (
            psycopg.connect(**warehouse["conninfo"])
            .execute(
                "select dataset_split, count(*) from marts.fct_feature_snapshot_monthly group by 1"
            )
            .fetchall()
        )
        got = dict(rows)
        assert got["train"] == expected["split_train_rows"]
        assert got["test"] == expected["split_test_rows"]
        assert got["excluded"] == expected["split_excluded_rows"]

    def test_reference_feature_golden_value(self, warehouse):
        # Product_A demand is a steady 10/month, so the y-1 3-month mean is exactly 10
        value = (
            psycopg.connect(**warehouse["conninfo"])
            .execute(
                "select ref_seasonal_demand_avg from marts.fct_feature_snapshot_monthly "
                "where product_code = 'Product_A' and month = date '2012-03-01'"
            )
            .fetchone()[0]
        )
        assert float(value) == warehouse["expected"]["product_a_ref_2012_03"]

    def test_lag_feature_golden_value(self, warehouse):
        # demand_lag_1m for 2012-03 = demand of 2012-02 = 10
        value = (
            psycopg.connect(**warehouse["conninfo"])
            .execute(
                "select demand_lag_1m from marts.fct_feature_snapshot_monthly "
                "where product_code = 'Product_A' and month = date '2012-03-01'"
            )
            .fetchone()[0]
        )
        assert float(value) == 10.0


class TestTrainingPublication:
    def test_three_model_runs_published(self, warehouse):
        rows = (
            psycopg.connect(**warehouse["conninfo"])
            .execute(
                "select model_name, wmape_test from forecast_output.forecast_runs order by model_name"
            )
            .fetchall()
        )
        assert len(rows) == 3
        assert all(w is not None and not math.isnan(float(w)) for _, w in rows)

    def test_lines_cover_train_and_test(self, warehouse):
        rows = (
            psycopg.connect(**warehouse["conninfo"])
            .execute("select model_name, count(*) from forecast_output.forecast_lines group by 1")
            .fetchall()
        )
        expected = warehouse["expected"]["lines_per_model"]
        assert all(count == expected for _, count in rows)

    def test_naive_alignment_zero_mismatches(self, warehouse):
        # the referee that caught the 80,037-mispredictions bug, now on fixture data
        mismatches = (
            psycopg.connect(**warehouse["conninfo"])
            .execute(
                """
            select count(*) from forecast_output.forecast_lines l
            join marts.fct_feature_snapshot_monthly s
              on s.product_code = l.product_code and s.month = l.target_month
            where l.model_name = 'seasonal_naive'
              and s.dataset_split in ('train', 'test')
              and abs(l.predicted_demand - s.ref_seasonal_demand_avg) > 0.001
            """
            )
            .fetchone()[0]
        )
        assert mismatches == 0

    def test_published_wmape_matches_published_predictions(self, warehouse):
        # the invariant the misalignment bug broke: the reported metric equals the
        # metric recomputed from the published predictions. Step 8.3: the marts
        # serve only the ACTIVE run (registry-gated), so the source-level form is
        # the order-independent equivalent here; the mart-level form - the served
        # active run's accuracy mart aggregate equals its published metric - is
        # asserted by the deployment-lifecycle serving test.
        rows = (
            psycopg.connect(**warehouse["conninfo"])
            .execute(
                """
            select runs.model_name, runs.wmape_test,
                   100.0 * sum(abs(l.predicted_demand - l.actual_demand))
                   / sum(l.actual_demand) as recomputed_wmape
            from forecast_output.forecast_runs runs
            join forecast_output.forecast_lines l
              on l.run_id = runs.run_id and l.model_name = runs.model_name
            where l.target_month between date '2016-01-01' and date '2016-06-01'
            group by 1, 2
            """
            )
            .fetchall()
        )
        assert len(rows) == 3
        for model_name, reported, recomputed in rows:
            assert abs(float(recomputed) - float(reported)) < 0.01, model_name


class TestChannelSupply:
    def test_steady_product_holds_about_two_months_of_supply(self, warehouse):
        # Product_A: steady 10/month, replenishment target ~4 months of cover with a
        # 2-month lead time -> on hand ~= 2 months -> months_of_supply ~= 2.0
        value = (
            psycopg.connect(**warehouse["conninfo"])
            .execute(
                "select months_of_supply from marts.fct_channel_supply_monthly "
                "where product_code = 'Product_A' and month = date '2015-06-01'"
            )
            .fetchone()[0]
        )
        assert 1.5 <= float(value) <= 2.5

    def test_intermittent_product_has_null_months_of_supply(self, warehouse):
        # Product_C has no trailing demand after 2011-06: the ratio is undefined
        value = (
            psycopg.connect(**warehouse["conninfo"])
            .execute(
                "select months_of_supply from marts.fct_channel_supply_monthly "
                "where product_code = 'Product_C' and month = date '2015-06-01'"
            )
            .fetchone()[0]
        )
        assert value is None
