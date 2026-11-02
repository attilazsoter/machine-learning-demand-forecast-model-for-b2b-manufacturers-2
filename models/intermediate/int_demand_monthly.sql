{{ config(materialized='table') }}

with product_universe as (
    select distinct product_code
    from {{ ref('stg_kaggle__order_history') }}
),

month_spine as (
    select date_trunc('month', d)::date as month
    from generate_series(date '2011-01-01', date '2016-12-31', interval '1 month') as d
),

grain as (
    select
        p.product_code,
        m.month
    from product_universe p
    cross join month_spine m
),

dated as (
    select
        product_code,
        date_trunc('month', order_date)::date as month,
        sum(order_demand) as demand_sum,
        count(*) as n_order_rows
    from {{ ref('stg_kaggle__order_history') }}
    where order_date is not null
      and order_date <= date '2016-12-31'
    group by
        product_code,
        date_trunc('month', order_date)::date
)

select
    g.product_code,
    g.month,
    coalesce(d.demand_sum, 0) as total_demand,
    coalesce(d.n_order_rows, 0) as n_order_rows
from grain g
left join dated d
    on d.product_code = g.product_code
   and d.month = g.month
