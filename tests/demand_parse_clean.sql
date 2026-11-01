-- All Order_Demand text in the source must parse cleanly (values like "(123)" are
-- returns and are parsed as negatives; anything else non-numeric would silently
-- become a floored zero).
select *
from {{ ref('stg_kaggle__order_history') }}
where not demand_parse_ok
