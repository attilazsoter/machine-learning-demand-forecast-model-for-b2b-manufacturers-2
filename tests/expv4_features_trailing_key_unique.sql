select
    product_code,
    month,
    count(*) as n
from {{ ref('expv4_features_trailing') }}
group by product_code, month
having count(*) > 1
