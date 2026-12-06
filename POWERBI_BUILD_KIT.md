# Power BI Build Kit — Demand Forecast Dashboard

A complete, click-by-click guide to building two flagship visuals in Power BI Desktop on top of the `marts` schema of this project's Supabase warehouse. All expected numbers below are verified against the live warehouse.

**Estimated time: ~10 minutes.**

## Troubleshooting: "EMAXCONNINSESSION - max clients reached in session mode (pool_size: 15)"

Cause: the **session pooler** ties every client connection to a dedicated server slot;
the free tier allows 15. Power BI Import opens several parallel connections per table,
so loading all tables at once bursts past the cap and the load cancels.

Fixes, in order of ease:

1. **Serialize the load**: File -> Options and settings -> Options -> CURRENT FILE ->
   Data Load -> uncheck "Parallel loading of tables", then retry.
2. **Load in two batches**: first `dim_product` + `fct_demand_monthly` +
   `fct_channel_supply_monthly`, apply changes, then add the remaining tables.
3. **Use the direct endpoint**: server `db.<project-ref>.supabase.co:5432` instead of
   the session pooler (same credentials; no 15-client cap; requires IPv6
   connectivity from the Windows machine). Do NOT switch to the transaction pooler
   (port 6543) - its prepared-statement semantics break Power BI loads.

---

## 1. Prerequisites

- **Power BI Desktop** (Windows).
- The 5 `SUPABASE_*` values from the project's `.env` file:

| Setting | Value |
|---|---|
| Host | `aws-0-us-east-1.pooler.supabase.com` |
| Port | `5432` |
| Database | `postgres` |
| User | `postgres.aialipspspvwskxhxobg` |
| Password | your DB password from `.env` (never share or commit it) |

---

## 2. Connect

1. Open Power BI Desktop → **Get Data** → **PostgreSQL database**.
2. In the server dialog, enter:
   - **Server:** `aws-0-us-east-1.pooler.supabase.com:5432`
   - **Database:** `postgres`
3. Choose **Database** authentication:
   - **User name:** `postgres.aialipspspvwskxhxobg`
   - **Password:** your DB password from `.env`
4. In the Navigator, select **Import** mode (recommended — the data is small) and load **ONLY** these tables:

| Schema | Table | Used for |
|---|---|---|
| marts | `dim_date` | date slicer |
| marts | `dim_product` | product attributes |
| marts | `dim_product_category` | category axis |
| marts | `fct_demand_monthly` | demand context |
| marts | `fct_channel_supply_monthly` | Visual 1 |
| marts | `fct_forecast_monthly` | forecast context |
| marts | `fct_forecast_accuracy_monthly` | Visual 2, scoreboard |
| forecast_output | `forecast_runs` | optional scoreboard card |

> **Warning:** do **NOT** load any `raw_`, `staging`, or `intermediate` models — they are large and irrelevant to these visuals.

---

## 3. DAX Measures

Create a dedicated measure table: **Home → Enter data →** name it `Forecast Measures` → **Load**. Then create each measure on that table (right-click the table → **New measure**) with the exact DAX below.

**Overall model WMAPE (respects all filters):**

```dax
WMAPE_Model =
DIVIDE(
    SUM(fct_forecast_accuracy_monthly[abs_error]),
    SUM(fct_forecast_accuracy_monthly[actual_demand])
) * 100
```

**Per-model variants:**

```dax
WMAPE - HistGB =
CALCULATE(
    [WMAPE_Model],
    fct_forecast_accuracy_monthly[model_name] = "hist_gradient_boosting"
)
```

```dax
WMAPE - seasonal naive =
CALCULATE(
    [WMAPE_Model],
    fct_forecast_accuracy_monthly[model_name] = "seasonal_naive"
)
```

**Forecast Value Added (negative = model beats naive):**

```dax
FVA = [WMAPE - HistGB] - [WMAPE - seasonal naive]
```

**At-risk products at 2016-06 (months_of_supply below 1.0):**

```dax
At-risk products =
CALCULATE(
    DISTINCTCOUNT(fct_channel_supply_monthly[product_code]),
    fct_channel_supply_monthly[month] = DATE(2016, 6, 1),
    fct_channel_supply_monthly[months_of_supply] < 1
)
```

**Average months of supply:**

```dax
Avg months_of_supply =
AVERAGE(fct_channel_supply_monthly[months_of_supply])
```

---

## 4. Visual 1 — Channel Months-of-Supply Risk

Base table: `fct_channel_supply_monthly`, filtered to `month = 2016-06-01` and `months_of_supply IS NOT NULL`.

1. **Insert a Table (or Matrix) visual.** Add the `fct_channel_supply_monthly` fields:
   - **Rows:** `product_code` (add `product_category` alongside)
   - **Values:** `months_of_supply`, `order_backlog_units`, `channel_inventory_units`
2. Add a **visual-level filter**: `month` is `6/1/2016` and `months_of_supply` **is not blank**.
3. Sort the visual by `months_of_supply` **ascending** (worst products first).
4. **Conditional formatting** on `months_of_supply` (select the field in Values → Conditional formatting → Background color → Format by rules):
   - Red if value **< 1.0**
   - Yellow if value **between 1.0 and 2.0**
   - Green if value **>= 2.0**
5. Add a **Card visual** bound to `[At-risk products]`. Expected value: **424** (out of 2,160 products; 159 have NULL `months_of_supply` — those are excluded by the is-not-blank filter; the rest are fine).
6. Add a **Slicer visual** on `month` so users can move between months.

**Callout — the 5 worst products at 2016-06 (`months_of_supply = 0.00`):**

| Product | Order backlog (units) |
|---|---|
| Product_0001 | 12,299 |
| Product_0028 | 1,577 |
| Product_0044 | 935 |
| Product_0059 | 10 |
| Product_0057 | 9 |

---

## 5. Visual 2 — Category Forecast Accuracy

Base table: `fct_forecast_accuracy_monthly`.

1. **Insert a Clustered bar chart.**
   - **Axis:** `product_category`
   - **Values:** `[WMAPE - HistGB]` and `[WMAPE - seasonal naive]`
2. Add a **visual-level filter**: `month` between **2016-01-01 and 2016-06-01** (the locked test window). CRITICAL — this fact table contains TRAIN and TEST rows; without this filter the chart is wrong.
3. Also filter `model_name` as appropriate — the measures above already pin each model, so the bar pair works per category.
4. Sort the chart by `WMAPE - HistGB` **descending**.
5. Note: 4 categories — **002, 004, 014, 025** — have zero test-window demand, so WMAPE is undefined and they appear **blank** (excluded). This is expected.

**Story rows to call out:**

| Category | HistGB WMAPE % | Naive WMAPE % | Story |
|---|---|---|---|
| Category_020 | 135.1 | 317.5 | Model roughly **halves** the error vs naive |
| Category_027 | 289.7 | 130.0 | Model **loses badly** — the honest negative result |
| Category_033 | 22.5 | 20.1 | Best category overall |

**Full expected per-category test-window WMAPE (HistGB | naive), %:**

| Category | HistGB | Naive | | Category | HistGB | Naive |
|---|---|---|---|---|---|---|
| 001 | 48.4 | 50.7 | | 018 | 44.4 | 61.3 |
| 002 | — | — (zero demand) | | 019 | 37.8 | 36.8 |
| 003 | 83.9 | 208.0 | | 020 | 135.1 | 317.5 |
| 004 | — | — (zero demand) | | 021 | 57.6 | 82.7 |
| 005 | 36.4 | 51.6 | | 022 | 75.3 | 163.7 |
| 006 | 50.5 | 61.8 | | 023 | 99.1 | 224.5 |
| 007 | 54.2 | 50.5 | | 024 | 54.1 | 87.7 |
| 008 | 88.3 | 157.5 | | 025 | — | — (zero demand) |
| 009 | 77.8 | 161.9 | | 026 | 51.5 | 88.7 |
| 010 | 101.0 | 88.9 | | 027 | 289.7 | 130.0 |
| 011 | 70.2 | 73.0 | | 028 | 68.9 | 86.0 |
| 012 | 81.7 | 107.5 | | 029 | 73.0 | 74.8 |
| 013 | 79.8 | 132.3 | | 030 | 73.0 | 134.2 |
| 014 | — | — (zero demand) | | 031 | 48.8 | 52.4 |
| 015 | 69.8 | 82.2 | | 032 | 60.3 | 118.6 |
| 016 | 154.3 | 140.1 | | 033 | 22.5 | 20.1 |
| 017 | 96.0 | 89.7 | | | | |

---

## 6. QA Checklist

Add three card visuals bound to `[WMAPE - HistGB]`, `[WMAPE - seasonal naive]`, and `[WMAPE_Model]` with a page-level filter `month` between **2016-01-01 and 2016-06-01**, plus cards for `[FVA]` and `[At-risk products]`. Verify:

| Card | Expected value |
|---|---|
| WMAPE - HistGB | **39.71** |
| WMAPE - seasonal naive | **41.16** |
| WMAPE_Model (ridge_log1p context or filtered) | **45.89** (ridge_log1p test-window WMAPE) |
| FVA | **-1.45** (negative = model beats naive) |
| At-risk products | **424** |

**If the numbers differ:** the month filter or model filter is missing. The #1 mistake is forgetting the test-window filter on `fct_forecast_accuracy_monthly` — without it, train rows are included and the WMAPE card reads roughly **~166%**. Re-apply the `month between 2016-01-01 and 2016-06-01` filter (and the `model_name` filter for single-model cards), then re-check.

---

## 7. Wrap-up

Save the .pbix next to your project docs (do not commit credentials). The full build should take **~10 minutes**: connect (2 min), measures (3 min), Visual 1 (2 min), Visual 2 (2 min), QA (1 min).
