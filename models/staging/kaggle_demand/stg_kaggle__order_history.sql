with source as (
    select * from {{ source('kaggle', 'order_history') }}
),
parsed as (
    select
        product_code,
        warehouse,
        product_category,
        case
            when order_date ~ '^[0-9]{4}/[0-9]{1,2}/[0-9]{1,2}$'
                then to_date(order_date, 'YYYY/MM/DD')
        end as order_date,
        order_date as order_date_raw,
        case
            when trim(order_demand) ~ '^\([0-9]+\)$'
                then -1 * (substring(trim(order_demand) from 2 for length(trim(order_demand)) - 2))::bigint
            when trim(order_demand) ~ '^[0-9]+$'
                then trim(order_demand)::bigint
        end as order_demand_signed,
        (trim(order_demand) ~ '^(\([0-9]+\)|[0-9]+)$')::boolean as demand_parse_ok,
        order_demand as order_demand_raw
    from source
)
select
    product_code,
    warehouse,
    product_category,
    order_date,
    order_date_raw,
    order_demand_signed,
    greatest(coalesce(order_demand_signed, 0), 0)::bigint as order_demand,
    demand_parse_ok,
    order_demand_raw
from parsed
