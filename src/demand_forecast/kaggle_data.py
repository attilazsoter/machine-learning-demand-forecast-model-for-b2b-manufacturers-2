"""Shared loading + normalization for the Kaggle 'Forecasts for Product Demand' dataset
(felixzhao/productdemandforecasting).

Normalization rules (locked):
- Date: single uniform format %Y/%m/%d. Rows with a missing date (11,239 in the raw file)
  cannot be attributed to a month: they are kept with a null date and excluded from all
  monthly rollups (staging keeps them, 1:1 with the source).
- Order_Demand: values like "(1234)" are returns/corrections. They are parsed as negative
  integers into `order_demand_signed` (audit) while `order_demand` floors them at 0.
- Full-row duplicates (122,423 in the raw file) are genuine repeated order lines and are
  kept: demand is summed, never deduplicated.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

RAW_COLUMNS = ["product_code", "warehouse", "product_category", "order_date", "order_demand"]
NUM_RE = re.compile(r"^\(?(\d+)\)?$")

HISTORY_START = pd.Period("2011-01", freq="M")
HISTORY_END = pd.Period("2016-12", freq="M")  # 2017-01 is a partial month: excluded
HISTORY_END_TS = pd.Timestamp("2016-12-31")


def locate_csv() -> Path:
    """Download (anonymous public access) and return the dataset CSV path."""
    import kagglehub

    base = Path(kagglehub.dataset_download("felixzhao/productdemandforecasting"))
    candidates = sorted(base.rglob("*.csv"))
    if not candidates:
        raise FileNotFoundError(f"no CSV found under {base}")
    return candidates[0]


def load_raw(csv_path: Path | str) -> pd.DataFrame:
    """Raw file, verbatim strings (staging in dbt re-parses these 1:1)."""
    return pd.read_csv(csv_path, dtype=str)


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Typed, cleaned daily order lines (used by the generator and the EDA notebook)."""
    out = df.rename(
        columns={
            "Product_Code": "product_code",
            "Warehouse": "warehouse",
            "Product_Category": "product_category",
            "Date": "order_date",
            "Order_Demand": "order_demand",
        }
    )[RAW_COLUMNS].copy()
    for col in out.columns:
        out[col] = out[col].astype("string").str.strip()

    out["order_date"] = pd.to_datetime(out["order_date"], format="%Y/%m/%d", errors="coerce")

    raw = out["order_demand"]
    match = raw.str.extract(NUM_RE)
    value = pd.to_numeric(match[0], errors="coerce")
    sign = np.where(raw.str.startswith("("), -1, 1)
    out["order_demand_signed"] = (value * sign).astype("Int64")
    out["demand_parse_ok"] = out["order_demand_signed"].notna()
    # parse failures floor to 0 - identical to the dbt staging rule
    # (greatest(coalesce(signed, 0), 0)); astype on Int64 with NA would raise
    out["order_demand"] = out["order_demand_signed"].clip(lower=0).fillna(0).astype("int64")

    return out


def load_normalized(csv_path: Path | str) -> pd.DataFrame:
    return normalize(load_raw(csv_path))


def monthly_demand(normalized: pd.DataFrame) -> pd.DataFrame:
    """Product x month demand totals from dated rows <= 2016-12. Absent product-months
    mean zero demand; callers that need a dense panel zero-fill over HISTORY range."""
    dated = normalized.loc[
        normalized["order_date"].notna() & (normalized["order_date"] <= HISTORY_END_TS),
        ["product_code", "order_date", "order_demand"],
    ]
    dated = dated.assign(month=dated["order_date"].dt.to_period("M").dt.to_timestamp())
    return dated.groupby(["product_code", "month"], as_index=False).agg(
        total_demand=("order_demand", "sum"), n_order_rows=("order_demand", "size")
    )
