select
    product_category,
    count(*) as n_products,
    sum(total_demand) as total_demand,
    round(
        100.0 * sum(total_demand) / nullif(sum(sum(total_demand)) over (), 0),
        2
    ) as demand_share_pct
from {{ ref('dim_product') }}
group by product_category
