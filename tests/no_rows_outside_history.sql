-- History-window invariants, enforced at the layer where each rule lives:
-- - int_demand_monthly must never extend past the locked history end (2016-12-31);
--   the 53 rows the source carries in the partial 2017-01 tail stay in staging
--   (1:1 with the source) and are excluded from rollups there.
-- - every DATED staging row must fall inside the documented source span
--   (2011-01-08 .. 2017-01-09); undated rows are excluded by design.
with bad_int as (
    select
        'int_demand_monthly' as check_name,
        product_code,
        month::text as detail
    from {{ ref('int_demand_monthly') }}
    where month > date '2016-12-31'
),

bad_stg as (
    select
        'stg_date_outside_source_span' as check_name,
        product_code,
        coalesce(order_date::text, 'null') as detail
    from {{ ref('stg_kaggle__order_history') }}
    where order_date is not null
      and (order_date < date '2011-01-08' or order_date > date '2017-01-09')
)

select * from bad_int
union all
select * from bad_stg
