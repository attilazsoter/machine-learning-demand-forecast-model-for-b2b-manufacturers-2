with source as (
    select * from {{ source('supply', 'demand_attributes') }}
)
select
    product_code,
    product_category,
    month::date as month,
    order_backlog_units::numeric as order_backlog_units,
    channel_inventory_units::numeric as channel_inventory_units,
    high_season::smallint as high_season,
    fulfilled_units::numeric as fulfilled_units,
    demand_monthly_units::numeric as demand_monthly_units
from source
