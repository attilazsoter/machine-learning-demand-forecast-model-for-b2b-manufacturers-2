select
    product_code,
    month,
    count(*) as n
from {{ ref('expv1_features_category') }}
group by product_code, month
having count(*) > 1
