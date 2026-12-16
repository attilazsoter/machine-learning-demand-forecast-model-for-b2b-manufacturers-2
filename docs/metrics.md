# Metric definitions

Every metric below is implemented in the dbt marts (or computed by `training/train.py`
for model quality) and referenced from model docs. Definitions are deliberately
written so a non-technical stakeholder can audit them.

## Forecast quality (per `training/train.py`, published in `forecast_output.forecast_runs`)

| metric | definition | why this definition |
|---|---|---|
| **WMAPE** | `sum(abs(actual - forecast)) / sum(abs(actual)) × 100` | Weighted MAPE. Plain MAPE is undefined when `actual = 0`, and monthly product demand is full of zero months (see EDA - intermittency). WMAPE weights every product-month by its volume, so it is always defined and cannot be gamed by tiny series. |
| **Bias** | `sum(forecast - actual) / sum(actual) × 100` | Signed error. A model can have a good WMAPE while systematically over-forecasting (overstock risk) or under-forecasting (stockout risk). |
| **FVA** (forecast value add) | `WMAPE(model) - WMAPE(seasonal_naive)` | The seasonal-naive reference (mean demand of the same month ± 1 month last year) is cheap and surprisingly hard to beat. A model is only worth operating if its FVA is negative. We publish the comparison rather than hide it. This convention is enforced end to end: the publication validates declared FVA against it and stores the database-computed value. |

Evaluation window is locked: train on 2012-01 .. 2015-12, test on 2016-01 .. 2016-06.
The last six months of 2016 are left untouched as an optional future holdout.

## Inventory / channel intelligence (marts)

| metric | definition | mart column |
|---|---|---|
| **Months of supply** | opening channel stock ÷ mean demand of the trailing 3 months (excluding the current month) | `fct_channel_supply_monthly.months_of_supply` |
| **Order backlog** | unfilled customer orders at the opening of the month | `fct_channel_supply_monthly.order_backlog_units` |
| **Channel inventory** | units of the product sitting in the distribution channel at the opening of the month | `fct_channel_supply_monthly.channel_inventory_units` |
| **Demand share** | category demand ÷ total demand × 100 | `dim_product_category.demand_share_pct` |

## How the synthetic attributes stay honest

`channel_inventory` and `order_backlog` are synthetic (the Kaggle data has no supply
side), but they are **not random noise**. `scripts/gen_supply_attributes.py` runs a
causal flow simulation seeded at RNG(42):

- `backlog_close(t) = max(0, backlog_open(t) + demand(t) - fulfilled(t))`, where plants
  fulfil up to a capacity that covers ~105% of trailing demand plus a burn-down term of
  50% of the standing backlog.
- `channel_close(t) = channel_open(t) + replenishment(t-2) - sell-through(t)`, ordering
  up to ~4 months of trailing sell-through.
- Every published feature value is observed at the **opening** of its month, so no
  same-month demand can leak into the model (asserted by
  `tests/features_point_in_time.sql`).
- The generator emits its input demand as an audit column, and
  `tests/demand_reconciliation.sql` proves it matches the dbt-computed demand.
