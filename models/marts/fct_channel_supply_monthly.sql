with supply as (
    select * from {{ ref('stg_supply__demand_attributes') }}
),

coverage as (
    select
        s.*,
        avg(d.total_demand) over (
            partition by s.product_code
            order by s.month
            rows between 3 preceding and 1 preceding
        ) as demand_3m_avg
    from supply s
    join {{ ref('int_demand_monthly') }} d
        on d.product_code = s.product_code
       and d.month = s.month
)

select
    c.product_code,
    c.month,
    c.product_category,
    c.channel_inventory_units,
    c.order_backlog_units,
    c.fulfilled_units,
    c.high_season,
    round(c.demand_3m_avg, 4) as demand_3m_avg,
    round(c.channel_inventory_units / nullif(c.demand_3m_avg, 0), 2) as months_of_supply
from coverage c
