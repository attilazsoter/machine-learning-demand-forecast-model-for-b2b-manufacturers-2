"""Generate the synthetic supply-side attributes (channel inventory, order backlog,
high-season flag) with a causal, seeded simulation.

Design constraints (locked):
- Every value observed in month t must depend only on information available at the
  OPENING of month t (no same-month demand leakage into the ML features).
- Realistic manufacturing shapes, not noise: backlog and channel inventory are driven
  through explicit flow loops (demand -> fulfilment -> backlog; replenishment with
  lead time -> sell-through), seeded RNG(42), fully deterministic.

Feature semantics (the ML features):
- order_backlog_units          backlog at the OPENING of month t
- channel_inventory_units      channel stock at the OPENING of month t
- high_season                  binary category x month flag from the 2011-2015
                               seasonal profile only (never test-period data)

Outputs data/supply_attributes.csv; --push COPYs it into raw_supply.demand_attributes.
An audit copy of the input demand (`demand_monthly_units`) is emitted so a dbt
reconciliation test can prove generator and warehouse agree.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import kaggle_data  # noqa: E402
import supadb  # noqa: E402

LEAD_TIME_MONTHS = 2
CAPACITY_BUFFER = 1.05  # base capacity covers ~105% of trailing demand: surges create backlog
CAPACITY_BURN_RATE = 0.5  # plants ramp up on backlog: burn down 50% of it per month
REPLENISH_TARGET_MONTHS = 4.0  # order up to ~4 months of sell-through (L=2 -> ~2 on hand)
HIGH_SEASON_MONTHS = 4  # top-4 demand months per category are flagged


def seasonal_profile(demand: pd.DataFrame) -> pd.DataFrame:
    """Per-category monthly demand shares, 2011-2015 only (no test-period leakage)."""
    d = demand.copy()
    d["period"] = d["month"].dt.to_period("M")
    d = d[d["period"].dt.year <= 2015]
    d["year"] = d["period"].dt.year

    monthly = d.groupby(["product_category", "period"])["total_demand"].sum()
    yearly = d.groupby(["product_category", "year"])["total_demand"].sum()

    shares = monthly.reset_index(name="month_demand")
    shares["year"] = shares["period"].dt.year
    shares = shares.merge(
        yearly.reset_index(name="year_demand"), on=["product_category", "year"]
    )
    shares["share"] = shares["month_demand"] / shares["year_demand"].replace(0, np.nan)
    return shares


def build_attributes(normalized: pd.DataFrame) -> pd.DataFrame:
    demand = kaggle_data.monthly_demand(normalized)  # dated, non-negative, summed
    products = np.sort(normalized["product_code"].unique())
    category_of = normalized.groupby("product_code")["product_category"].agg(
        lambda s: s.iloc[0]
    )
    months = pd.period_range(kaggle_data.HISTORY_START, kaggle_data.HISTORY_END, freq="M")

    demand = demand.merge(
        category_of.rename("product_category"), left_on="product_code", right_index=True
    )
    shares = seasonal_profile(demand)
    shares["month_of_year"] = shares["period"].dt.month
    # average share per CALENDAR month across 2011-2015 (reviewer-gate fix: the
    # previous version keyed on year-month instances, which left the flag dead
    # outside 2011-2015)
    mean_share = shares.groupby(["product_category", "month_of_year"])["share"].mean()
    high_season_keys = {
        (category, month_num)
        for category, month_num in mean_share.groupby(level=0)
        .nlargest(HIGH_SEASON_MONTHS)
        .reset_index(level=0, drop=True)
        .index
    }
    # category x calendar-month seasonal index rescaled so that its mean is 1
    season_index = mean_share.groupby(level=0).transform(
        lambda s: s / s[s > 0].mean() if (s > 0).any() else 1.0
    )

    rows: list[dict] = []
    rng = np.random.default_rng(42)

    for product in products:
        category = category_of[product]
        p_demand = (
            demand.loc[demand["product_code"] == product]
            .assign(period=lambda f: f["month"].dt.to_period("M"))
            .set_index("period")["total_demand"]
            .reindex(months, fill_value=0)
            .astype(float)
            .to_numpy()
        )
        season_by_month = season_index.loc[category].reindex(
            range(1, 13), fill_value=1.0
        )
        cat_season = season_by_month.to_numpy(dtype=float)

        backlog_close = 0.0
        channel_close = 0.0
        pipeline = np.zeros(LEAD_TIME_MONTHS)  # pipeline[0] arrives this month

        for t, month in enumerate(months):
            trailing = p_demand[max(0, t - 12) : t]
            base_capacity = max(
                1.0, CAPACITY_BUFFER * (trailing.mean() if trailing.size else 1.0)
            )
            noise = rng.uniform(0.9, 1.1)
            capacity = max(
                1.0,
                round((base_capacity + CAPACITY_BURN_RATE * backlog_close) * cat_season[month.month - 1] * noise),
            )

            # --- backlog loop: fulfil from capacity, remainder becomes backlog ---
            backlog_open = backlog_close
            fulfilable = backlog_open + p_demand[t]
            fulfilled = min(fulfilable, capacity)
            backlog_close = max(0.0, fulfilable - fulfilled)

            # --- channel loop: replenishment arrives with lead time L ---
            channel_open = channel_close
            arriving = pipeline[0]
            pipeline = np.roll(pipeline, -1)
            pipeline[-1] = 0.0
            available = channel_open + arriving
            sell_through = min(p_demand[t], available)
            channel_close = available - sell_through  # >= 0 by construction

            # place a new order to hold REPLENISH_TARGET_MONTHS of sell-through
            target = REPLENISH_TARGET_MONTHS * (
                p_demand[max(0, t - 6) : t].mean() if t else 1.0
            )
            inventory_position = channel_close + pipeline.sum()
            pipeline[-1] = max(0.0, target - inventory_position)

            rows.append(
                {
                    "product_code": product,
                    "product_category": category,
                    "month": month.to_timestamp(),
                    "order_backlog_units": backlog_open,
                    "channel_inventory_units": channel_open,
                    "high_season": int((category, month.month) in high_season_keys),
                    "fulfilled_units": fulfilled,
                    "demand_monthly_units": p_demand[t],
                }
            )

    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--push", action="store_true", help="COPY result into raw_supply")
    parser.add_argument("--csv", default="data/supply_attributes.csv")
    args = parser.parse_args()

    csv_path = kaggle_data.locate_csv()
    normalized = kaggle_data.load_normalized(csv_path)
    attrs = build_attributes(normalized)

    out = Path(args.csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    attrs.to_csv(out, index=False)

    nonzero_backlog = (attrs["order_backlog_units"] > 0).mean()
    corr_bd = attrs["order_backlog_units"].corr(attrs["demand_monthly_units"])
    corr_cd = attrs["channel_inventory_units"].corr(attrs["demand_monthly_units"])
    print(f"rows: {len(attrs)}  products: {attrs['product_code'].nunique()}")
    print(f"backlog>0 share: {nonzero_backlog:.1%}  corr(backlog, demand)={corr_bd:.3f}")
    print(f"corr(channel_inventory, demand)={corr_cd:.3f}")

    if args.push:
        frame = attrs.copy()
        frame["month"] = frame["month"].dt.strftime("%Y-%m-%d")
        with supadb.connect() as conn:
            count = supadb.copy_frame(conn, frame, "raw_supply", "demand_attributes")
        print(f"raw_supply.demand_attributes: {count} rows loaded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
