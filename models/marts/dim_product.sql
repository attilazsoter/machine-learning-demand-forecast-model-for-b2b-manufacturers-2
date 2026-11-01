with base as (
    select distinct
        product_code,
        product_category
    from {{ ref('stg_kaggle__order_history') }}
),

stats as (
    select
        product_code,
        count(*) filter (where total_demand > 0) as active_months,
        min(month) filter (where total_demand > 0) as first_demand_month,
        max(month) filter (where total_demand > 0) as last_demand_month,
        sum(total_demand) as total_demand,
        avg(total_demand) as avg_monthly_demand
    from {{ ref('int_demand_monthly') }}
    group by product_code
)

select
    b.product_code,
    b.product_category,
    s.active_months,
    s.first_demand_month,
    s.last_demand_month,
    s.total_demand,
    s.avg_monthly_demand
from base b
left join stats s
    on s.product_code = b.product_code
