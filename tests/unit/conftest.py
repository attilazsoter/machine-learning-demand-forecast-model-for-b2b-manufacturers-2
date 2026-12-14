"""Shared fixtures: build raw-like and normalized frames without any network or DB.

The raw builder mimics the Kaggle CSV column names and string types so every test
exercises the real normalize() path."""

import pandas as pd
import pytest


def raw_frame(rows: list[tuple[str, str, str, str, str]]) -> pd.DataFrame:
    """rows: (product_code, warehouse, product_category, date_str_or_empty, demand_str)."""
    return pd.DataFrame(
        rows,
        columns=["Product_Code", "Warehouse", "Product_Category", "Date", "Order_Demand"],
        dtype=str,
    )


def seasonal_raw_rows() -> list[tuple[str, str, str, str, str]]:
    """Product A: demand only in Nov/Dec of 2011-2016 (seasonal).
    Product B: uniform demand every month of 2011-2016 (flat)."""
    rows = []
    for year in range(2011, 2017):
        for month in range(1, 13):
            date = f"{year}/{month}/15"
            rows.append(
                ("Product_A", "Whse_A", "Category_001", date, "500" if month in (11, 12) else "0")
            )
            rows.append(("Product_B", "Whse_A", "Category_002", date, "100"))
    # a returns line, a garbage line, an undated line, a 2017 line, a duplicate
    rows.append(("Product_A", "Whse_A", "Category_001", "2015/11/15", "(50)"))
    rows.append(("Product_A", "Whse_A", "Category_001", "2015/11/15", "not-a-number"))
    rows.append(("Product_B", "Whse_A", "Category_002", "", "10"))
    rows.append(("Product_B", "Whse_A", "Category_002", "2017/01/15", "77"))
    rows.append(("Product_B", "Whse_A", "Category_002", "2011/01/15", "100"))
    return rows


@pytest.fixture
def raw_frame_factory():
    return raw_frame


@pytest.fixture
def seasonal_normalized():
    from demand_forecast import kaggle_data

    return kaggle_data.normalize(raw_frame(seasonal_raw_rows()))
