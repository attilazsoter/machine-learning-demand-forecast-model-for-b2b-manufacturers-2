-- Step 8.3: COMPARATIVE reporting surface - all models of the ACTIVE run
-- (naive baseline and FVA context included; an as-yet-unpromoted sibling
-- stays available for comparison here). Authoritative production serving is
-- fct_production_forecast_monthly, filtered by BOTH the active run_id and
-- model_name. Historical runs remain untouched in forecast_output.
select
    l.run_id,
    l.model_name,
    l.product_code,
    l.target_month,
    l.predicted_demand,
    l.actual_demand
from {{ ref('stg_ml__forecast_lines') }} l
where
    l.run_id in (
        select run_id from {{ ref('int_active_model_run') }}
    )
