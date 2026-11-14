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
),

lags as (
    -- Phase 2 promotion (tournament winner expv2_features_lags): short demand lags
    -- capture level shifts the year-ago reference cannot see. Prior-months-only,
    -- zero-coalesced for pre-history months (the panel's own zero convention).
    select
        product_code,
        month,
        coalesce(lag(total_demand, 1) over (partition by product_code order by month), 0) as demand_lag_1m,
        coalesce(lag(total_demand, 2) over (partition by product_code order by month), 0) as demand_lag_2m
    from demand
)

select
    d.product_code,
    d.month,
    d.total_demand as target_order_demand,
    r.ref_seasonal_demand_avg,
    a.order_backlog_units,
    a.channel_inventory_units,
    a.high_season,
    l.demand_lag_1m,
    l.demand_lag_2m
from demand d
join ref r
    on r.product_code = d.product_code
   and r.target_month = d.month
join attributes a
    on a.product_code = d.product_code
   and a.month = d.month
join lags l
    on l.product_code = d.product_code
   and l.month = d.month
