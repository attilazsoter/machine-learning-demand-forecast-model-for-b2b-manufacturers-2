# Machine-Learning Demand Forecast Model for B2B Manufacturers

[![CI](https://github.com/attilazsoter/machine-learning-demand-forecast-model-for-b2b-manufacturers-2/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/attilazsoter/machine-learning-demand-forecast-model-for-b2b-manufacturers-2/actions/workflows/ci.yml?query=branch%3Amain)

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
    M --> T["train.py<br/>seasonal-naive, ridge, HistGB<br/>provenance + sha256 artifacts"]
    T -->|"staging COPY"| ST[(publication_staging<br/>loading dock)]
    ST -->|"ONE transaction:<br/>publish_training_run"| F[(forecast_output)]
    F --> M
    F --> REG[("model_registry<br/>candidates, gates,<br/>audit, artifacts")]
    REG -->|"promote / rollback<br/>(deployment gates)"| ACT["int_active_model_run<br/>the active identity"]
    ACT --> PROD["fct_production_forecast_monthly<br/>AUTHORITATIVE production serving"]
    ACT --> CMP["fct_forecast_monthly +<br/>accuracy: COMPARATIVE<br/>(naive + siblings)"]
    ACT --> MON["rpt_model_monitoring<br/>historical evaluation performance,<br/>simulated degradation signal"]
    PROD --> P["Power BI / dbt docs"]
    CMP --> P
    MON --> P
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
  `fct_production_forecast_monthly` (**authoritative production serving** — exactly
  the actively promoted model of the active run),
  `fct_forecast_monthly` + `fct_forecast_accuracy_monthly` (**comparative**: every
  model of the active run, naive baseline included),
  `rpt_model_monitoring` (historical evaluation performance + simulated
  degradation signal), `rpt_registry_state` (the model lifecycle cards).
- **`forecast_output`** — written by `train.py` through the atomic publication
  (one transaction: staging → runs/lines → candidate registrations → sha256-
  verified artifacts → audit → staging cleanup), read back by dbt. The ML handoff
  is a table contract, not a notebook.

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

With the six promoted features, gradient boosting **beats** the seasonal-naive reference for the first time (FVA −1.55 under the established FVA = WMAPE(model) − WMAPE(naive) definition — negative means the model outperforms; the unrounded Phase 6 result rounds to −1.55 from the table's 39.6 vs 41.2): recent demand (m-1, m-2) captures level shifts the year-ago average cannot see. The Phase 2 variant tournament (5 variants, `experiments` schema) found the winning features: category one-hots and a continuous seasonal index added nothing, trailing statistics nearly closed the gap, and the demand lags closed it. Every variant's honest result is kept in the repo.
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
.venv/bin/dbt build --profiles-dir . --select int_active_model_run+ rpt_registry_state
# if the rebuild fails: re-run the same command (idempotent recovery)

# 5. docs
.venv/bin/dbt docs generate --profiles-dir . && .venv/bin/dbt docs serve --profiles-dir .

# 6. local verification (no cloud account needed)
#    prerequisites: Docker (for the ephemeral postgres:17 container), uv
#    the runner provisions the warehouse, registry, dbt project and a trained
#    run from scratch, then executes the full 190-test battery
bash scripts/run_local_integration_tests.sh
```

Credentials are read from environment variables only (`SUPABASE_HOST/PORT/DB/USER/
PASSWORD`, optional `KAGGLE_USERNAME/KEY`) — see `.env.example`, nothing is committed.
`analysis/eda_product_demand.ipynb` is committed executed; it is exploration, not logic —
every cleaning rule it motivated lives in dbt.

## Data & license

- The original project code is released under the [MIT License](LICENSE)
  (Copyright © 2026 Attila Zsoter). The MIT License applies to this
  repository's original code and documentation only — it does not supersede
  third-party dependency licenses or the dataset's terms of use described
  below.
- Source data: ["Forecasts for Product Demand"](https://www.kaggle.com/datasets/felixzhao/productdemandforecasting)
  (Kaggle, felixzhao) — historical order lines 2011-01 … 2017-01, 1,048,575 rows,
  2,160 products, 33 categories, 4 warehouses. The CSV is **not** committed; it is
  fetched by the ingestion script (Kaggle account terms apply).
- `order_backlog`, `channel_inventory`, `high_season` are synthetic (this dataset has no
  supply side), generated by a seeded causal simulation — documented and audited in
  `scripts/gen_supply_attributes.py` and `docs/metrics.md`.

## Automated verification (CI — not CD)

`.github/workflows/ci.yml` runs on every push and pull request, with least
privilege (`contents: read`), pinned third-party actions (full commit SHAs),
per-job timeouts, concurrency cancellation, and a checksum-pinned gitleaks:

1. **lint** — `ruff check` + `ruff format --check` over the whole repository.
2. **secret scan** — gitleaks 8.24.3 (checksum-verified download) over the full
   history and the working tree, redacted.
3. **tests** — the full 190-test battery against an ephemeral PostgreSQL 17
   service container: fixtures provision the warehouse, the model registry, the
   dbt project and a trained run from scratch, exactly like the local runner.
   No repository secrets exist by design; the only environment variable is the
   ephemeral loopback connection string under the credential-scrubbed contract.

This is **automated verification, not automated deployment**: model deployment
is a controlled, human-approved registry procedure (promotion with eligibility
gates and audit), never a pipeline step. The workflow has been executed on
GitHub-hosted runners against commit `a8a8a11` (run #6): **all three jobs
passed — lint, secret scan, dependency audit, and the full test battery
(190 passed, 0 failed, 0 skipped, in 136.83 s)**.

## Model governance & integrity (summary)

- **Publication:** one database transaction; independent trusted-snapshot
  validation of declared evaluation metrics (window/split consistency, exact
  evaluation populations, staged actuals vs the trusted snapshot, WMAPE
  recomputation within a documented tolerance, FVA consistency, degenerate-
  population refusal) — the database stores its **own computed** metrics, not
  the caller's claims.
- **Deployment:** promotion only through eligibility gates (evaluation-vs-baseline
  improvement, champion-challenger key-level population comparison, dirty-tree
  ineligibility, exactly-one-active), with dual audit records; rollback with a
  horizon precheck; every registered prediction immutable after registration.
- **Least privilege:** publication is a training-role capability; promotion,
  rollback and registration are deployment/owner capabilities; monitoring and
  reporting roles read marts and registry metadata cards only — never artifacts,
  base registry tables, or raw predictions.
- **Storage control:** an owner-configured admission cap with in-transaction
  database-size measurement (application-level guard, not a provider limit).
- **Lifecycle narrative:** the full train → publish → promote → serve →
  monitor → retrain loop, with recovery procedures and honest monitoring
  scope: [docs/model_lifecycle.md](docs/model_lifecycle.md).

## Implemented vs deferred

**Implemented and locally verified (190 tests, ephemeral PostgreSQL 17):** the
full warehouse pipeline; point-in-time feature engineering with leakage tests;
three-model training with honest baseline comparison; atomic model publication
with trusted metric validation; the model registry with promotion/rollback/
rejection gates, provenance and audit; registry-gated production serving with
comparative analytics; monitoring surfaces; the CI verification workflow.

**Deferred (documented, not built):** the live Supabase migration and the
restricted production roles (Stage II); scheduled or drift-triggered automated
retraining; alerting integrations; the semantic layer; cross-snapshot model
comparisons; automated cloud deployment (deliberately out of scope — deployment
is a governed human decision).

**What "verified" means here:** every capability above is exercised by the test
battery against disposable PostgreSQL 17 databases. No step of this portfolio
has been executed against a live cloud environment — that boundary is deliberate
and documented.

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
  rebuild `dbt build --select int_active_model_run+ rpt_registry_state`; (3) Power BI changes at the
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
