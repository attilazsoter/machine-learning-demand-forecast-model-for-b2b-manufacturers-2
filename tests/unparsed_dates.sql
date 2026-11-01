-- Every row that HAS a date string must yield a parsed date. If Postgres ever rejects
-- a format, this test fails instead of the rows being silently dropped from monthly
-- rollups.
select *
from {{ ref('stg_kaggle__order_history') }}
where order_date_raw is not null
  and order_date is null
