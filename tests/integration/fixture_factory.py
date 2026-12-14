"""Controlled fixture dataset for integration tests.

Design principles:
- tiny (3 products x 72 months = 216 demand rows) but shape-faithful to the real data
- every expected value is hand-derivable; the patterns are chosen so top-4
  high-season selection is unambiguous (strictly increasing within the year)
- covers the interesting edges: a returns-only month (floors to 0), an intermittent
  product (zero-filled panel, NULL months_of_supply), the locked split windows
"""

from __future__ import annotations

import pandas as pd

PRODUCTS = ("Product_A", "Product_B", "Product_C")
MONTHS = pd.period_range("2011-01", "2016-12", freq="M")


def raw_rows() -> list[tuple[str, str, str, str, str]]:
    """Rows as (product, warehouse, category, date_str, demand_str) - Kaggle shape."""
    rows: list[tuple[str, str, str, str, str]] = []
    for period in MONTHS:
        year, month = period.year, period.month
        date = f"{year}/{month}/15"
        # Product_A: steady 10/month; one returns-only month (2014-06 floors to 0)
        if (year, month) == (2014, 6):
            rows.append(("Product_A", "Whse_A", "Category_001", date, "(10)"))
        else:
            rows.append(("Product_A", "Whse_A", "Category_001", date, "10"))
        # Product_B: 10*month - strictly increasing, so top-4 high season = {9..12}
        # (warehouse must be one of the locked accepted values: Whse_A/C/J/S)
        rows.append(("Product_B", "Whse_J", "Category_002", date, str(10 * month)))
        # Product_C: intermittent - demand only in the first half of 2011
        if year == 2011 and month <= 6:
            rows.append(("Product_C", "Whse_C", "Category_001", date, "7"))
    return rows


def expected() -> dict:
    """Hand-derivable golden expectations for the fixture."""
    return {
        "n_products": 3,
        "n_months": 72,
        "demand_rows": 3 * 72,  # dense panel from dbt
        "product_a_monthly": 10.0,
        "product_a_returns_month": pd.Timestamp("2014-06-01"),  # floors to 0
        "product_c_first_gap": pd.Timestamp("2011-07-01"),  # zero-filled: no orders
        "first_feature_month": pd.Timestamp("2012-02-01"),  # 2012-01 lacks full y-1 window
        "product_a_ref_2012_03": 10.0,  # mean(dense 2011-02..2011-04) = 10
        "feature_rows": 3 * 59,  # 2012-02 .. 2016-12
        "split_train_rows": 3 * 47,  # 2012-02 .. 2015-12
        "split_test_rows": 3 * 6,  # 2016-01 .. 2016-06
        "split_excluded_rows": 3 * 6,  # 2016-07 .. 2016-12
        "product_b_high_season_months": {9, 10, 11, 12},
        "lines_per_model": 3 * 53,  # train (47) + test (6) scored rows per model;
        # excluded months are never scored, so not 3 * 59
    }


def raw_frame() -> pd.DataFrame:
    """The fixture as a raw Kaggle-shaped frame (string columns)."""
    return pd.DataFrame(
        raw_rows(),
        columns=["Product_Code", "Warehouse", "Product_Category", "Date", "Order_Demand"],
        dtype=str,
    )


def build_all() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """One call: raw fixture -> normalized -> simulated supply attributes + expectations."""
    from demand_forecast import kaggle_data, simulate

    raw = raw_frame()
    normalized = kaggle_data.normalize(raw)
    supply = simulate.build_attributes(normalized)
    return raw, supply, expected()
