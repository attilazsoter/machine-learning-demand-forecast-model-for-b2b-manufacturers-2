{{ config(materialized='table') }}

with base as (
    select
        f.product_code,
        f.month,
        d.product_category,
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
    left join {{ ref('dim_product') }} d
        on f.product_code = d.product_code
)

select
    base.*,
    case when base.product_category = 'Category_001' then 1 else 0 end as cat_001,
    case when base.product_category = 'Category_002' then 1 else 0 end as cat_002,
    case when base.product_category = 'Category_003' then 1 else 0 end as cat_003,
    case when base.product_category = 'Category_004' then 1 else 0 end as cat_004,
    case when base.product_category = 'Category_005' then 1 else 0 end as cat_005,
    case when base.product_category = 'Category_006' then 1 else 0 end as cat_006,
    case when base.product_category = 'Category_007' then 1 else 0 end as cat_007,
    case when base.product_category = 'Category_008' then 1 else 0 end as cat_008,
    case when base.product_category = 'Category_009' then 1 else 0 end as cat_009,
    case when base.product_category = 'Category_010' then 1 else 0 end as cat_010,
    case when base.product_category = 'Category_011' then 1 else 0 end as cat_011,
    case when base.product_category = 'Category_012' then 1 else 0 end as cat_012,
    case when base.product_category = 'Category_013' then 1 else 0 end as cat_013,
    case when base.product_category = 'Category_014' then 1 else 0 end as cat_014,
    case when base.product_category = 'Category_015' then 1 else 0 end as cat_015,
    case when base.product_category = 'Category_016' then 1 else 0 end as cat_016,
    case when base.product_category = 'Category_017' then 1 else 0 end as cat_017,
    case when base.product_category = 'Category_018' then 1 else 0 end as cat_018,
    case when base.product_category = 'Category_019' then 1 else 0 end as cat_019,
    case when base.product_category = 'Category_020' then 1 else 0 end as cat_020,
    case when base.product_category = 'Category_021' then 1 else 0 end as cat_021,
    case when base.product_category = 'Category_022' then 1 else 0 end as cat_022,
    case when base.product_category = 'Category_023' then 1 else 0 end as cat_023,
    case when base.product_category = 'Category_024' then 1 else 0 end as cat_024,
    case when base.product_category = 'Category_025' then 1 else 0 end as cat_025,
    case when base.product_category = 'Category_026' then 1 else 0 end as cat_026,
    case when base.product_category = 'Category_027' then 1 else 0 end as cat_027,
    case when base.product_category = 'Category_028' then 1 else 0 end as cat_028,
    case when base.product_category = 'Category_029' then 1 else 0 end as cat_029,
    case when base.product_category = 'Category_030' then 1 else 0 end as cat_030,
    case when base.product_category = 'Category_031' then 1 else 0 end as cat_031,
    case when base.product_category = 'Category_032' then 1 else 0 end as cat_032,
    case when base.product_category = 'Category_033' then 1 else 0 end as cat_033
from base
