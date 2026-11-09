select
    product_code,
    month,
    count(*) as n
from {{ ref('expv2_features_lags') }}
group by product_code, month
having count(*) > 1
