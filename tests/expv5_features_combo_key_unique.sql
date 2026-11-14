select
    product_code,
    month,
    count(*) as n
from {{ ref('expv5_features_combo') }}
group by product_code, month
having count(*) > 1
