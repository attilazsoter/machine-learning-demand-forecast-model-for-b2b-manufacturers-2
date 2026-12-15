{{ config(materialized='table') }}

-- Interim latest-published-run selection (Step 8.2c): the single run whose
-- predictions the serving marts expose. Materialized as a TABLE so ONE
-- coordinated rebuild freezes the selection for BOTH downstream reporting
-- chains (fct_forecast_monthly via int_forecast_lines, and
-- fct_forecast_accuracy_monthly via int_forecast_accuracy_monthly): a training
-- run published after this table is built does NOT change what the marts serve
-- until the next coordinated rebuild.
--
-- Deterministic ordering: trained_at DESC, run_id DESC. Every row of one run
-- shares the publication transaction's timestamp, so a run can never be split
-- across selections; the run_id tie-break is deterministic but NOT necessarily
-- chronological (run ids end in a random suffix).
--
-- INTERIM MECHANISM, NOT DEPLOYMENT APPROVAL: Step 8.3 replaces recency-based
-- serving with registry-gated serving of the active model.
select
    run_id,
    trained_at
from {{ ref('stg_ml__forecast_runs') }}
order by trained_at desc, run_id desc
limit 1
