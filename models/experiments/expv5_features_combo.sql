-- Variant: combination of the two round-1 partial winners — short demand
-- lags (1m, 2m) plus trailing statistics (3m mean, 6m mean, 6m sample
-- stddev, 12m nonzero share). All windows end at 1 preceding month, so
-- features are point-in-time safe.

with variant_feats as (
    select
        product_code,
        month,
        coalesce(lag(total_demand, 1) over w, 0) as demand_lag_1m,
        coalesce(lag(total_demand, 2) over w, 0) as demand_lag_2m,
        coalesce(avg(total_demand) over (
            w2 rows between 3 preceding and 1 preceding
        ), 0) as demand_3m_mean,
        coalesce(avg(total_demand) over (
            w2 rows between 6 preceding and 1 preceding
        ), 0) as demand_6m_mean,
        coalesce(stddev_samp(total_demand) over (
            w2 rows between 6 preceding and 1 preceding
        ), 0) as demand_6m_std,
        coalesce(avg(case when total_demand > 0 then 1.0 else 0.0 end) over (
            w2 rows between 12 preceding and 1 preceding
        ), 0) as nonzero_share_12m
    from {{ ref('int_demand_monthly') }}
    window
        w as (partition by product_code order by month),
        w2 as (partition by product_code order by month)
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
    v.demand_lag_1m,
    v.demand_lag_2m,
    v.demand_3m_mean,
    v.demand_6m_mean,
    v.demand_6m_std,
    v.nonzero_share_12m,
    case
        when b.month between date '2016-01-01' and date '2016-06-01' then 'test'
        when b.month between date '2012-01-01' and date '2015-12-01' then 'train'
        else 'excluded'
    end as dataset_split
from base b
join variant_feats v
    on v.product_code = b.product_code
   and v.month = b.month
