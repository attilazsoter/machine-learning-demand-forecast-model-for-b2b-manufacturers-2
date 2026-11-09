-- Fails when (product_code, month) is not unique in expv3_features_seasonal.
select
    product_code,
    month,
    count(*) as n_rows
from {{ ref('expv3_features_seasonal') }}
group by product_code, month
having count(*) > 1
