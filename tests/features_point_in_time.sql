-- Independent point-in-time verification: recompute the locked seasonal-lag feature
-- directly from the raw staging rows (NOT from int_demand_monthly, which the feature
-- model itself builds on) and require an exact match. Also proves no same-month or
-- future-month demand entered the feature.
with raw_monthly as (
    select
        product_code,
        date_trunc('month', order_date)::date as month,
        sum(order_demand) as total_demand
    from {{ ref('stg_kaggle__order_history') }}
    where order_date is not null
      and order_date <= date '2016-12-31'
    group by
        product_code,
        date_trunc('month', order_date)::date
),

expected as (
    select
        f.product_code,
        f.month,
        avg(r.total_demand) as expected_ref
    from {{ ref('int_features_monthly') }} f
    join raw_monthly r
        on r.product_code = f.product_code
       and r.month in (
            (f.month - interval '13 month')::date,
            (f.month - interval '12 month')::date,
            (f.month - interval '11 month')::date
        )
    group by f.product_code, f.month
    having count(*) = 3
)

select
    e.product_code,
    e.month,
    e.expected_ref,
    f.ref_seasonal_demand_avg
from expected e
join {{ ref('int_features_monthly') }} f
    on f.product_code = e.product_code
   and f.month = e.month
where abs(e.expected_ref - f.ref_seasonal_demand_avg) > 0.000001
