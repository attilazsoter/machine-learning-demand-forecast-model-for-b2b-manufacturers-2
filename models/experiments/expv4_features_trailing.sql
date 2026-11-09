-- Variant: trailing demand statistics (3m/6m means, 6m std, 12m nonzero share).
-- All window frames end at 1 preceding, so features for target month m use only
-- months before m (point-in-time safe by construction).

with trailing_stats as (
    select
        product_code,
        month,
        avg(total_demand) over trailing_3m as demand_3m_mean,
        avg(total_demand) over trailing_6m as demand_6m_mean,
        stddev_samp(total_demand) over trailing_6m as demand_6m_std,
        avg(case when total_demand > 0 then 1.0 else 0.0 end) over trailing_12m as nonzero_share_12m
    from {{ ref('int_demand_monthly') }}
    window
        trailing_3m as (partition by product_code order by month rows between 3 preceding and 1 preceding),
        trailing_6m as (partition by product_code order by month rows between 6 preceding and 1 preceding),
        trailing_12m as (partition by product_code order by month rows between 12 preceding and 1 preceding)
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
        f.high_season,
        case
            when f.month between date '2012-01-01' and date '2015-12-01' then 'train'
            when f.month between date '2016-01-01' and date '2016-06-01' then 'test'
            else 'excluded'
        end as dataset_split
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
    b.dataset_split,
    coalesce(t.demand_3m_mean, 0) as demand_3m_mean,
    coalesce(t.demand_6m_mean, 0) as demand_6m_mean,
    coalesce(t.demand_6m_std, 0) as demand_6m_std,
    coalesce(t.nonzero_share_12m, 0) as nonzero_share_12m
from base b
left join trailing_stats t
    on t.product_code = b.product_code
   and t.month = b.month
