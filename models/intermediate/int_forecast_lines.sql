select
    run_id,
    model_name,
    product_code,
    target_month,
    predicted_demand,
    actual_demand
from {{ ref('stg_ml__forecast_lines') }}
