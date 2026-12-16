# Machine-Learning Demand Forecast Model for B2B Manufacturers

**dbt + Supabase feature pipeline and demand forecast** for a manufacturing company with
2,160 products across 33 categories — built the way a manufacturing FP&A / supply-chain
team would actually consume it: a governed SQL layer feeding Power BI, with a small,
deterministic ML job that writes its forecasts back into the warehouse.

The project answers two business questions end to end:

1. **What will demand be next month, per product?** — with an honest benchmark against
   seasonal naive, published whether the model wins or loses.
2. **Is the distribution channel positioned to serve that demand?** — channel inventory
   vs trailing demand (months of supply), order backlog concentration, high-season flags.

Everything is reproducible from source data with three commands (see
[Runbook](#runbook)). No notebook-only logic, no copy-paste cleaning: the production
cleaning lives in dbt staging, the exploration notebook imports the same loader module.

## Architecture

```mermaid
flowchart LR
    K["Kaggle CSV<br/>(1,048,575 order lines)"] -->|"scripts/ingest_kaggle.py"| R[(raw_kaggle)]
    G["scripts/gen_supply_attributes.py<br/>causal simulation, seed 42"] --> S[(raw_supply)]
    R --> V["staging (views)<br/>1:1 typed, parsed"]
    S --> V
    V --> I["intermediate (views)<br/>dense monthly panel,<br/>point-in-time features"]
    I --> M[(marts: dims + fcts)]
    M --> T["training/train.py<br/>seasonal-naive, ridge, HistGB"]
    T --> F[(forecast_output)]
    F --> M
    M --> P["Power BI / dbt docs"]
```

- **`staging`** — one view per source table, 1:1. All parsing happens here exactly once:
  the uniform `YYYY/MM/DD` dates, the parenthesized negative demands (returns) floored
  at 0 with the signed value kept for audit, the null-date rows quarantined.
- **`intermediate`** — the modeling logic: zero-filled **product × month demand panel**
  (a month with no orders *is* a zero-demand month), the locked point-in-time feature
  table, the seasonal-naive baseline, the forecast join.
- **`marts`** — tables for consumption: `dim_date`, `dim_product`,
  `dim_product_category`, `fct_demand_monthly`, `fct_channel_supply_monthly`,
  `fct_feature_snapshot_monthly` (the auditable training matrix),
  `fct_forecast_monthly`, `fct_forecast_accuracy_monthly`.
- **`forecast_output`** — written by `training/train.py`, read back by dbt. The ML
  handoff is a table contract, not a notebook.

## The locked modeling design

| element | value |
|---|---|
| Target | `order_demand` (monthly units, floored at 0) |
| Feature (i) | mean demand of the same month last year and the months before/after it (all from year − 1) |
| Feature (ii) | order backlog at the opening of the month (synthetic, causal) |
| Feature (iii) | channel inventory at the opening of the month (synthetic, causal) |
| Feature (iv) | category high-season binary flag (from the 2011–2015 profile only) |
| Feature (v) | demand lag m-1 and m-2 (promoted from the Phase 2 variant tournament; opening-of-month basis) |
| Train / test | 2012-01 – 2015-12 / **H1 2016** (locked; Jul–Dec 2016 untouched, 2011 is lag warm-up) |
| Models | seasonal naive (reference) · Ridge (log1p features/target) · HistGradientBoosting (log1p features/target) |
| Metric | **WMAPE** (+ bias, FVA vs naive) — MAPE is unusable with zero-demand months |

**Benchmark results on the locked test window (H1 2016, 12,960 product-months):**

| model | test WMAPE |
|---|---|
| seasonal naive (reference) | **41.2%** |
| HistGradientBoosting | **39.6%** |
| Ridge (log1p) | 45.9% |

With the six promoted features, gradient boosting **beats** the seasonal-naive reference for the first time (FVA -1.55): recent demand (m-1, m-2) captures level shifts the year-ago average cannot see. The Phase 2 variant tournament (5 variants, `experiments` schema) found the winning features: category one-hots and a continuous seasonal index added nothing, trailing statistics nearly closed the gap, and the demand lags closed it. Every variant's honest result is kept in the repo.
`tests/features_point_in_time.sql` recomputes every feature from raw rows and fails on
any future leakage; `tests/demand_reconciliation.sql` proves the synthetic generator and
the dbt aggregation agree row by row.

## Questions Power BI can ask from the marts

| question | mart |
|---|---|
| Which products will run out of channel cover next quarter? (`months_of_supply` < 1) | `fct_channel_supply_monthly` |
| Where is unfilled demand piling up? (backlog by category, product) | `fct_channel_supply_monthly` |
| Which categories / SKUs drive forecast error? (WMAPE cut by category) | `fct_forecast_accuracy_monthly` |
| How big is the high-season swing per category? | `fct_demand_monthly` + `high_season` |
| Is the model better than last year's seasonal pattern, per category? (FVA) | `fct_forecast_accuracy_monthly` |

## Runbook

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt

# 1. one-time: create schemas on the Supabase "Demand Plan" project
psql "$SUPABASE_CONNECTION_STRING" -f scripts/bootstrap_supabase.sql

# 2. load sources ( Kaggle download is anonymous via kagglehub; set KAGGLE_* env vars
#    only if anonymous access is unavailable )
.venv/bin/python scripts/ingest_kaggle.py                 # -> raw_kaggle.order_history
.venv/bin/python scripts/gen_supply_attributes.py --push  # -> raw_supply.demand_attributes

# 3. build the warehouse (all tests run as part of build)
.venv/bin/dbt build --profiles-dir .

# 4. train + publish, promote the candidate, then rebuild serving
.venv/bin/python training/train.py
# promotion is a deployment decision (registry-gated serving):
#   forecast_output.promote_candidate(<registry_id>, ...) as role_deploy
.venv/bin/dbt build --profiles-dir . --select int_active_model_run+
# if the rebuild fails: re-run the same command (idempotent recovery)

# 5. docs
.venv/bin/dbt docs generate --profiles-dir . && .venv/bin/dbt docs serve --profiles-dir .
```

Credentials are read from environment variables only (`SUPABASE_HOST/PORT/DB/USER/
PASSWORD`, optional `KAGGLE_USERNAME/KEY`) — see `.env.example`, nothing is committed.
`analysis/eda_product_demand.ipynb` is committed executed; it is exploration, not logic —
every cleaning rule it motivated lives in dbt.

## Data & license

- Source data: ["Forecasts for Product Demand"](https://www.kaggle.com/datasets/felixzhao/productdemandforecasting)
  (Kaggle, felixzhao) — historical order lines 2011-01 … 2017-01, 1,048,575 rows,
  2,160 products, 33 categories, 4 warehouses. The CSV is **not** committed; it is
  fetched by the ingestion script (Kaggle account terms apply).
- `order_backlog`, `channel_inventory`, `high_season` are synthetic (this dataset has no
  supply side), generated by a seeded causal simulation — documented and audited in
  `scripts/gen_supply_attributes.py` and `docs/metrics.md`.

## Known limitations

- One evaluation split, one horizon (next-month). Rolling-origin validation is the next
  step, not a rewrite.
- 11,239 source rows (1.1%) have no date and are excluded from monthly rollups.
- The synthetic supply side encodes *a* plausible replenishment policy, not the
  manufacturer's real one — every number it produces is explainable from the flow
  equations in `docs/metrics.md`.
- **Serving = the actively promoted model (Step 8.3, registry-gated):** `fct_production_forecast_monthly`
  is the AUTHORITATIVE production surface — exactly the model the registry marks
  `active`, selected by both `run_id` and `model_name` via `int_active_model_run`
  (read through `v_model_registry_metadata`; the transformation layer has no
  direct registry-table, artifact or promotion/rollback access). The two existing
  marts (`fct_forecast_monthly`, `fct_forecast_accuracy_monthly`) are the
  COMPARATIVE surface: every model of the active run — naive baseline and FVA
  context, plus any as-yet-unpromoted sibling — for accuracy analysis; they never
  present an unpromoted sibling as production.
  **Three visibility layers:** (1) registry activation is authoritative at the
  promotion/rollback commit; (2) database reporting changes at the next coordinated
  rebuild `dbt build --select int_active_model_run+`; (3) Power BI changes at the
  next dataset refresh after that. If a promotion succeeds and the rebuild fails,
  reporting keeps its previous (possibly partially refreshed) state — recovery is
  simply re-running the same idempotent command; registry and historical data are
  never touched by a rebuild. **No active model means empty serving — no fallback**
  to candidates or the latest published run.
  **Concurrency limitations (documented, no orchestration added):** within one
  coordinated rebuild all surfaces consume the same frozen selection; concurrent
  independent rebuilds can interleave and briefly expose mixed states; an external
  reader may see per-mart staleness for the duration of a rebuild.
  **Power BI cutover:** the new production mart is the authoritative source for
  production forecast visuals; existing visuals/datasets are not redirected
  automatically — re-pointing and refresh verification are a later-stage task.
  **Stage II migration note:** removing the 8.2c `int_latest_published_run` model
  file does not drop its previously materialized relation in an existing
  environment — dropping that obsolete relation is a Stage II migration item.

## Model registry & provenance

Every training run publishes through one database transaction
(`forecast_output.publish_training_run`): the prediction lines are COPY-ed into a
staging loading dock, the serialized model artifacts are checksum-verified
(sha256 recomputed database-side from the stored bytes), both deployable models are
registered as candidates, audit rows are appended and the staged batch is cleared.
A crash or connection loss before the commit leaves nothing anywhere.

Each candidate carries its provenance: the exact Git commit it was trained on,
whether the working tree was dirty, a deterministic SHA-256 fingerprint of the
feature-snapshot content (identifies the data; the data itself lives in the
dbt-built snapshot), the sha256 of `uv.lock`, the pipeline generator version and
the actual train/test month bounds.

**Dirty-tree policy:** a dirty working tree makes a run *experimental* —
`train.py` refuses it in release mode; `--allow-dirty` publishes it for research
with `git_dirty = true` recorded, and the registry's promotion gate refuses such
candidates as deployment-ineligible: they can never become the active production
model.

**Generated artifacts & secrets:** `dbt target/` directories and `.env` are
gitignored and must stay that way. dbt manifests embed environment values resolved
at build time and `.env` holds real credentials — neither may ever be committed or
uploaded as CI artifacts without sanitization.
