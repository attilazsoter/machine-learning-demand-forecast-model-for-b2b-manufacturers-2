select
    f.product_code,
    p.product_category,
    f.month,
    f.ref_seasonal_demand_avg,
    f.order_backlog_units,
    f.channel_inventory_units,
    f.high_season,
    f.demand_lag_1m,
    f.demand_lag_2m,
    f.target_order_demand,
    case
        when f.month between date '2016-01-01' and date '2016-06-01' then 'test'
        when f.month between date '2012-01-01' and date '2015-12-01' then 'train'
        else 'excluded'
    end as dataset_split
from {{ ref('int_features_monthly') }} f
left join {{ ref('dim_product') }} p
    on p.product_code = f.product_code
