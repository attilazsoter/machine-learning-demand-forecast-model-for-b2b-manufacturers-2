with lines as (
    select * from {{ ref('int_forecast_lines') }}
),

demand as (
    select product_code, month, total_demand from {{ ref('int_demand_monthly') }}
)

select
    l.run_id,
    l.model_name,
    l.product_code,
    d.month,
    d.total_demand as actual_demand,
    l.predicted_demand,
    (l.predicted_demand - d.total_demand) as error,
    abs(l.predicted_demand - d.total_demand) as abs_error
from lines l
join demand d
    on d.product_code = l.product_code
   and d.month = l.target_month
