-- The generator's audit copy of monthly demand must agree with the dbt-computed
-- demand aggregation (staging/supply is an independent load path from staging/kaggle).
with supply as (
    select
        product_code,
        month,
        demand_monthly_units
    from {{ ref('stg_supply__demand_attributes') }}
),

demand as (
    select product_code, month, total_demand
    from {{ ref('int_demand_monthly') }}
)

select
    coalesce(s.product_code, d.product_code) as product_code,
    coalesce(s.month, d.month) as month,
    s.demand_monthly_units,
    d.total_demand
from supply s
full outer join demand d
    on d.product_code = s.product_code
   and d.month = s.month
where coalesce(s.demand_monthly_units, 0) <> coalesce(d.total_demand, 0)
