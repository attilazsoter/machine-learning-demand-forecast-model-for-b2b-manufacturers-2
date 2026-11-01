select
    product_code,
    month,
    total_demand,
    n_order_rows
from {{ ref('int_demand_monthly') }}
