"""Ingest the Kaggle 'Forecasts for Product Demand' dataset into Supabase.

Loads the raw file VERBATIM (all five columns as text) into raw_kaggle.order_history,
so the dbt staging layer does the real parsing 1:1, like an actual source system
would deliver it. Idempotent: truncates before each load.
"""

from __future__ import annotations

import argparse

import pandas as pd

from demand_forecast import data_io, kaggle_data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-download", action="store_true", help="reuse kagglehub cache")
    args = parser.parse_args()

    csv_path = kaggle_data.locate_csv()
    raw = kaggle_data.load_raw(csv_path)
    raw = raw.rename(
        columns={
            "Product_Code": "product_code",
            "Warehouse": "warehouse",
            "Product_Category": "product_category",
            "Date": "order_date",
            "Order_Demand": "order_demand",
        }
    )[kaggle_data.RAW_COLUMNS]

    with data_io.connect() as conn:
        count = data_io.copy_frame(conn, raw, "raw_kaggle", "order_history")
    print(f"raw_kaggle.order_history: {count} rows loaded (verbatim source rows)")
    if count != len(pd.DataFrame(raw)):
        print("ERROR: row count mismatch after COPY")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
