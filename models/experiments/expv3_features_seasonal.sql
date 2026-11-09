-- Variant expv3_features_seasonal:
-- base features + continuous category x calendar-month seasonality index.
-- The index is derived from the 2011-2015 window only (locked profile window,
-- same convention as high_season) and is a point-in-time-safe, calendar-based
-- feature: it depends only on the target month's calendar month, not on any
-- data at or after the target month.

with yearly as (
    select
        p.product_category,
        extract(year from d.month) as yr,
        sum(d.total_demand) as year_total
    from {{ ref('int_demand_monthly') }} d
    join {{ ref('dim_product') }} p
        on p.product_code = d.product_code
    where extract(year from d.month) between 2011 and 2015
    group by p.product_category, extract(year from d.month)
),

monthly as (
    select
        p.product_category,
        extract(year from d.month) as yr,
        extract(month from d.month) as month_of_year,
        sum(d.total_demand) as month_total
    from {{ ref('int_demand_monthly') }} d
    join {{ ref('dim_product') }} p
        on p.product_code = d.product_code
    where extract(year from d.month) between 2011 and 2015
    group by
        p.product_category,
        extract(year from d.month),
        extract(month from d.month)
),

idx as (
    select
        m.product_category,
        m.month_of_year,
        avg(m.month_total / nullif(y.year_total, 0)) as category_month_seasonal_index
    from monthly m
    join yearly y
        on y.product_category = m.product_category
       and y.yr = m.yr
    group by m.product_category, m.month_of_year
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
    coalesce(i.category_month_seasonal_index, 1.0 / 12) as category_month_seasonal_index,
    case
        when b.month between date '2016-01-01' and date '2016-06-01' then 'test'
        when b.month between date '2012-01-01' and date '2015-12-01' then 'train'
        else 'excluded'
    end as dataset_split
from base b
left join idx i
    on i.product_category = b.product_category
   and i.month_of_year = extract(month from b.month)
