-- Staging dates must stay inside the locked analysis window: no undated rows are
-- tested here (they keep order_date null), but dated rows outside 2011..2016 or the
-- partial 2017-01 tail must never enter monthly rollups.
select *
from {{ ref('stg_kaggle__order_history') }}
where order_date is not null
  and (order_date < date '2011-01-01' or order_date > date '2016-12-31')
