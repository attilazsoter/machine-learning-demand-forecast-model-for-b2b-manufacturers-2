with source as (
    select * from {{ source('ml', 'forecast_lines') }}
)
select
    run_id,
    model_name,
    product_code,
    target_month::date as target_month,
    predicted_demand::numeric as predicted_demand,
    actual_demand::numeric as actual_demand
from source
