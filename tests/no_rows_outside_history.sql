-- Demand totals must reconcile across the layer boundary: the monthly rollup must
-- contain exactly the dated, non-2017 staging demand. This catches a broken history
-- cutoff (the partial 2017-01 tail leaking into rollups) or silently dropped rows -
-- neither of which is visible from the rollup model itself.
with stg_total as (
    select coalesce(sum(order_demand), 0) as total
    from {{ ref('stg_kaggle__order_history') }}
    where order_date is not null
      and order_date <= date '2016-12-31'
),

int_total as (
    select coalesce(sum(total_demand), 0) as total
    from {{ ref('int_demand_monthly') }}
)

select
    stg_total.total as staging_demand,
    int_total.total as rollup_demand
from stg_total
cross join int_total
where stg_total.total <> int_total.total
