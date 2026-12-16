-- Step 8.3: AUTHORITATIVE production serving - exactly the actively promoted
-- model of the actively promoted run (both run_id AND model_name come from the
-- registry; an unpromoted sibling of the same run is never presented as
-- production). Empty when no model is active: no fallback to candidates or to
-- the latest published run. Promotion/rollback take effect in reporting at the
-- next coordinated rebuild (dbt build --select int_active_model_run+), and in
-- Power BI at the next dataset refresh after that.
select
    f.run_id,
    f.model_name,
    f.product_code,
    f.product_category,
    f.month,
    f.predicted_demand,
    f.actual_demand
from {{ ref('fct_forecast_monthly') }} f
join {{ ref('int_active_model_run') }} a
    on f.run_id = a.run_id
   and f.model_name = a.model_name
