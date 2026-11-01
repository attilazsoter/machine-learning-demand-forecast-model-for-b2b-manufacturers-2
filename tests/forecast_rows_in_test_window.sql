-- Every published prediction must target the locked test window (H1 2016).
select *
from {{ ref('fct_forecast_monthly') }}
where month < date '2016-01-01'
   or month > date '2016-06-01'
