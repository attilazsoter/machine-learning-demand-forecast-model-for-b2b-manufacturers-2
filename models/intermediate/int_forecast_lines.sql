-- 8.2c: only the latest PUBLISHED run is served (int_latest_published_run);
-- historical runs remain untouched in forecast_output.forecast_lines. The
-- accuracy chain inherits this filter through this model, so both serving
-- chains always expose the same single run.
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
        select run_id from {{ ref('int_latest_published_run') }}
    )
