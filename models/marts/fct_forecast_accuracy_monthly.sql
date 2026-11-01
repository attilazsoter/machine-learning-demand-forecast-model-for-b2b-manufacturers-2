select
    a.run_id,
    a.model_name,
    a.product_code,
    p.product_category,
    a.month,
    a.actual_demand,
    a.predicted_demand,
    a.error,
    a.abs_error,
    case
        when a.actual_demand > 0
            then 100.0 * abs(a.predicted_demand - a.actual_demand) / a.actual_demand
    end as abs_pct_error
from {{ ref('int_forecast_accuracy_monthly') }} a
left join {{ ref('dim_product') }} p
    on p.product_code = a.product_code
