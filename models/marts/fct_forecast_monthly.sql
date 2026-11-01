select
    l.run_id,
    l.model_name,
    l.product_code,
    p.product_category,
    l.target_month as month,
    l.predicted_demand,
    l.actual_demand
from {{ ref('int_forecast_lines') }} l
left join {{ ref('dim_product') }} p
    on p.product_code = l.product_code
