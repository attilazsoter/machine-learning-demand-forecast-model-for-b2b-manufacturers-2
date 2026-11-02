{{ config(materialized='table') }}

with demand as (
    select * from {{ ref('int_demand_monthly') }}
),

ref as (
    -- Locked feature (i): mean demand of the same month last year and the months
    -- prior to and following it, all from the previous calendar year (y-1 months
    -- m-1, m, m+1). Strictly in the past relative to the target month.
    select
        d.product_code,
        d.month as target_month,
        avg(r.total_demand) as ref_seasonal_demand_avg
    from demand d
    join demand r
        on r.product_code = d.product_code
       and r.month in (
            (d.month - interval '13 month')::date,
            (d.month - interval '12 month')::date,
            (d.month - interval '11 month')::date
        )
    group by d.product_code, d.month
    having count(*) = 3
),

attributes as (
    select
        product_code,
        month,
        order_backlog_units,
        channel_inventory_units,
        high_season
    from {{ ref('stg_supply__demand_attributes') }}
)

select
    d.product_code,
    d.month,
    d.total_demand as target_order_demand,
    r.ref_seasonal_demand_avg,
    a.order_backlog_units,
    a.channel_inventory_units,
    a.high_season
from demand d
join ref r
    on r.product_code = d.product_code
   and r.target_month = d.month
join attributes a
    on a.product_code = d.product_code
   and a.month = d.month
