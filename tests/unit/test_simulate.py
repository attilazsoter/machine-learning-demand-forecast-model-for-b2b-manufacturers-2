"""Unit tests for the causal supply-attribute simulation.

These encode the invariants that make the synthetic data honest:
- opening-of-month semantics (backlog_open[t] == backlog_close[t-1], same for channel)
- non-negativity of every physical quantity
- high_season = calendar-month flag derived from 2011-2015 only, alive in 2016
  (regression test for the year-month keying bug caught in code review)
- full determinism under the fixed seed
- the demand audit column must reproduce the input demand exactly"""

import pandas as pd

N_MONTHS = 12 * 6  # 2011-01 .. 2016-12


class TestBuildAttributes:
    def test_shape_and_span(self, seasonal_normalized):
        from demand_forecast.simulate import build_attributes

        attrs = build_attributes(seasonal_normalized)
        assert len(attrs) == 2 * N_MONTHS  # 2 products x 72 months
        assert attrs["month"].min() == pd.Timestamp("2011-01-01")
        assert attrs["month"].max() == pd.Timestamp("2016-12-01")

    def test_audit_demand_matches_input(self, seasonal_normalized):
        from demand_forecast.simulate import build_attributes

        attrs = build_attributes(seasonal_normalized)
        # the generator echoes its input demand; tests/demand_reconciliation.sql
        # enforces the same agreement inside the warehouse
        a = attrs[attrs["product_code"] == "Product_A"]
        # Product_A orders 500 in Nov/Dec of every year (plus one 50-return floored
        # to 0 and one undated line dropped): audit must reflect that, not invent
        assert a[a["month"].dt.month == 11]["demand_monthly_units"].max() == 500.0
        assert a[a["month"].dt.month == 6]["demand_monthly_units"].eq(0).all()

    def test_physical_quantities_never_negative(self, seasonal_normalized):
        from demand_forecast.simulate import build_attributes

        attrs = build_attributes(seasonal_normalized)
        assert (attrs["order_backlog_units"] >= 0).all()
        assert (attrs["channel_inventory_units"] >= 0).all()
        assert (attrs["fulfilled_units"] >= 0).all()

    def test_backlog_flow_recurrence(self, seasonal_normalized):
        # The flow equation must hold exactly from the OUTPUT columns alone:
        #   opening[t+1] == max(0, opening[t] + demand[t] - fulfilled[t])
        # This validates both the opening-of-month semantics and the fulfilment loop
        # without depending on internal state.
        from demand_forecast.simulate import build_attributes

        attrs = build_attributes(seasonal_normalized)
        for _, group in attrs.groupby("product_code"):
            g = group.sort_values("month").reset_index(drop=True)
            expected_open = 0.0
            for i in range(len(g)):
                assert g["order_backlog_units"][i] == expected_open
                expected_open = max(
                    0.0,
                    g["order_backlog_units"][i]
                    + g["demand_monthly_units"][i]
                    - g["fulfilled_units"][i],
                )

    def test_starts_from_empty_state(self, seasonal_normalized):
        from demand_forecast.simulate import build_attributes

        attrs = build_attributes(seasonal_normalized)
        first_month = attrs[attrs["month"] == pd.Timestamp("2011-01-01")]
        assert (first_month["order_backlog_units"] == 0.0).all()
        assert (first_month["channel_inventory_units"] == 0.0).all()

    def test_backlog_accumulates_when_demand_surges(self):
        # capacity adapts to TRAILING demand, so steady high demand never backlogs;
        # a 10x demand surge must - capacity (trailing ~10k) cannot cover 100k
        from demand_forecast.simulate import build_attributes

        rows = []
        for month in range(1, 13):
            rows.append(("Product_X", "Whse_A", "Category_009", f"2011/{month}/15", "10000"))
            rows.append(("Product_X", "Whse_A", "Category_009", f"2012/{month}/15", "100000"))
        import pandas as pd

        from demand_forecast import kaggle_data

        attrs = build_attributes(
            kaggle_data.normalize(
                pd.DataFrame(
                    rows,
                    columns=[
                        "Product_Code",
                        "Warehouse",
                        "Product_Category",
                        "Date",
                        "Order_Demand",
                    ],
                    dtype=str,
                )
            )
        )
        x = attrs[attrs["product_code"] == "Product_X"].sort_values("month")
        surge = x[x["month"].dt.year == 2012]
        # the FIRST surge month still opens with an empty backlog (the surge hits
        # during it); every later surge month carries a growing backlog
        assert (surge["order_backlog_units"].iloc[1:] > 0).all()
        assert surge["order_backlog_units"].max() > 100000  # the surge piles up real backlog

    def test_high_season_flagged_months_alive_in_test_period(self, seasonal_normalized):
        # REGRESSION: the flag was once keyed on year-months, which left it dead
        # outside 2011-2015. It must be a calendar-month flag that also fires in 2016.
        from demand_forecast.simulate import build_attributes

        attrs = build_attributes(seasonal_normalized)
        a = attrs[attrs["product_code"] == "Product_A"]
        flagged = a[a["high_season"] == 1]["month"].dt.month.unique()
        assert len(flagged) > 0
        assert set(flagged).issubset({11, 12})  # A's demand lives in Nov/Dec only
        assert (
            a[(a["month"].dt.year == 2016) & (a["month"].dt.month == 12)]["high_season"].iloc[0]
            == 1
        )

    def test_high_season_count_bounded_by_history(self, seasonal_normalized):
        from demand_forecast.simulate import build_attributes

        attrs = build_attributes(seasonal_normalized)
        b = attrs[attrs["product_code"] == "Product_B"]
        flagged = b[b["high_season"] == 1]["month"].dt.month.nunique()
        assert flagged == 4  # B has all 12 months of history -> exactly top-4 flagged

    def test_deterministic_under_fixed_seed(self, seasonal_normalized):
        from demand_forecast.simulate import build_attributes

        first = build_attributes(seasonal_normalized)
        second = build_attributes(seasonal_normalized)
        pd.testing.assert_frame_equal(first, second)
