"""Unit tests for the Kaggle load/normalize rules - the three locked cleaning rules:
parenthesized returns parsed negative then floored, undated rows kept with null date,
duplicates kept (summed downstream, never deduplicated)."""

import pandas as pd


class TestNormalize:
    def test_parenthesized_demand_is_signed_then_floored(self, raw_frame_factory):
        from demand_forecast import kaggle_data

        out = kaggle_data.normalize(
            raw_frame_factory(
                [
                    ("Product_A", "Whse_A", "Category_001", "2015/11/15", "(50)"),
                    ("Product_A", "Whse_A", "Category_001", "2015/11/15", "500"),
                ]
            )
        )
        assert out["order_demand_signed"].tolist() == [-50, 500]
        assert out["order_demand"].tolist() == [0, 500]  # floored for modeling
        assert out["demand_parse_ok"].all()

    def test_whitespace_and_garbage_handling(self, raw_frame_factory):
        from demand_forecast import kaggle_data

        out = kaggle_data.normalize(
            raw_frame_factory(
                [
                    ("Product_A", "Whse_A", "Category_001", "2015/11/15", " 100 "),
                    ("Product_A", "Whse_A", "Category_001", "2015/11/15", "not-a-number"),
                ]
            )
        )
        assert out["order_demand"].tolist() == [100, 0]  # garbage -> parse fails -> 0
        assert out["demand_parse_ok"].tolist() == [True, False]
        assert out["order_demand_signed"].isna().tolist() == [False, True]

    def test_undated_rows_are_kept_with_null_date(self, raw_frame_factory):
        from demand_forecast import kaggle_data

        out = kaggle_data.normalize(
            raw_frame_factory(
                [
                    ("Product_A", "Whse_A", "Category_001", "", "10"),
                    ("Product_A", "Whse_A", "Category_001", "2015/11/15", "20"),
                ]
            )
        )
        assert len(out) == 2  # kept, not dropped
        assert out["order_date"].isna().tolist() == [True, False]

    def test_uniform_date_format_parsed(self, raw_frame_factory):
        from demand_forecast import kaggle_data

        out = kaggle_data.normalize(
            raw_frame_factory(
                [
                    ("Product_A", "Whse_A", "Category_001", "2012/7/27", "100"),
                ]
            )
        )
        assert out["order_date"].iloc[0] == pd.Timestamp("2012-07-27")

    def test_returns_survive_as_signed_audit(self, raw_frame_factory):
        from demand_forecast import kaggle_data

        out = kaggle_data.normalize(
            raw_frame_factory(
                [
                    ("Product_A", "Whse_A", "Category_001", "2015/11/15", "(1234)"),
                ]
            )
        )
        assert out["order_demand_signed"].iloc[0] == -1234


class TestMonthlyDemand:
    def test_duplicates_are_summed_not_deduplicated(self, raw_frame_factory):
        from demand_forecast import kaggle_data

        out = kaggle_data.monthly_demand(
            kaggle_data.normalize(
                raw_frame_factory(
                    [
                        ("Product_A", "Whse_A", "Category_001", "2015/11/15", "10"),
                        ("Product_A", "Whse_A", "Category_001", "2015/11/15", "10"),
                    ]
                )
            )
        )
        assert out["total_demand"].iloc[0] == 20  # two identical order lines are two orders

    def test_partial_2017_month_is_excluded(self, raw_frame_factory):
        from demand_forecast import kaggle_data

        out = kaggle_data.monthly_demand(
            kaggle_data.normalize(
                raw_frame_factory(
                    [
                        ("Product_A", "Whse_A", "Category_001", "2016/12/15", "10"),
                        ("Product_A", "Whse_A", "Category_001", "2017/01/15", "77"),
                    ]
                )
            )
        )
        assert pd.Timestamp("2017-01-01") not in out["month"].values
        assert out["total_demand"].iloc[0] == 10

    def test_undated_rows_excluded_from_rollups(self, raw_frame_factory):
        from demand_forecast import kaggle_data

        out = kaggle_data.monthly_demand(
            kaggle_data.normalize(
                raw_frame_factory(
                    [
                        ("Product_A", "Whse_A", "Category_001", "", "999"),
                        ("Product_A", "Whse_A", "Category_001", "2015/11/15", "10"),
                    ]
                )
            )
        )
        assert len(out) == 1 and out["total_demand"].iloc[0] == 10

    def test_returns_floored_before_summing(self, raw_frame_factory):
        from demand_forecast import kaggle_data

        out = kaggle_data.monthly_demand(
            kaggle_data.normalize(
                raw_frame_factory(
                    [
                        ("Product_A", "Whse_A", "Category_001", "2015/11/15", "(50)"),
                        ("Product_A", "Whse_A", "Category_001", "2015/11/15", "30"),
                    ]
                )
            )
        )
        assert out["total_demand"].iloc[0] == 30  # floored: -50 does not offset sales

    def test_absent_product_months_are_not_invented_here(self, raw_frame_factory):
        # zero-filling to a dense panel is the dbt layer's job (int_demand_monthly);
        # this function reports only observed months
        from demand_forecast import kaggle_data

        out = kaggle_data.monthly_demand(
            kaggle_data.normalize(
                raw_frame_factory(
                    [
                        ("Product_A", "Whse_A", "Category_001", "2015/01/15", "10"),
                        ("Product_A", "Whse_A", "Category_001", "2015/03/15", "10"),
                    ]
                )
            )
        )
        assert len(out) == 2  # February absent: caller decides zero-fill policy
