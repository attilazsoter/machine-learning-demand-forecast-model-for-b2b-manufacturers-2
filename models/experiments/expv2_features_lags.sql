-- Variant: short demand lags (1m and 2m).
-- Lags are computed over the demand panel, so a missing pre-history month is
-- already 0 by the panel's convention; coalesce to 0 for the first rows.
-- Features for target month m only use months before m (point-in-time safe).

with lags as (
    select
        product_code,
        month,
        coalesce(lag(total_demand, 1) over w, 0) as demand_lag_1m,
        coalesce(lag(total_demand, 2) over w, 0) as demand_lag_2m
    from {{ ref('int_demand_monthly') }}
    window w as (partition by product_code order by month)
),

base as (
    select
        f.product_code,
        f.month,
        p.product_category,
        f.target_order_demand,
        f.ref_seasonal_demand_avg,
        f.order_backlog_units,
        f.channel_inventory_units,
        f.high_season
    from {{ ref('int_features_monthly') }} f
    join {{ ref('dim_product') }} p
        on p.product_code = f.product_code
)

select
    b.product_code,
    b.month,
    b.product_category,
    b.target_order_demand,
    b.ref_seasonal_demand_avg,
    b.order_backlog_units,
    b.channel_inventory_units,
    b.high_season,
    l.demand_lag_1m,
    l.demand_lag_2m,
    case
        when b.month between date '2016-01-01' and date '2016-06-01' then 'test'
        when b.month between date '2012-01-01' and date '2015-12-01' then 'train'
        else 'excluded'
    end as dataset_split
from base b
join lags l
    on l.product_code = b.product_code
   and l.month = b.month
