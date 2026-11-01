select
    product_code,
    month,
    lag(total_demand, 12) over (
        partition by product_code
        order by month
    ) as seasonal_naive_demand
from {{ ref('int_demand_monthly') }}
