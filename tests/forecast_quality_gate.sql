-- Model quality gate (DEPLOYMENT-TIME check, not an every-build check):
-- the best non-naive model must beat seasonal naive by at least
-- quality_gate_min_improvement WMAPE points. Enable with:
--   dbt build --vars '{"quality_gate_min_improvement": 1.0}'
-- Without the var the gate is inert (threshold 0 makes it advisory-only):
--   improvement < 0 means the model LOSES to naive and would fail even at 0.
-- Empty forecast_runs (bootstrap build before the first training) passes trivially.
{% set min_improvement = var('quality_gate_min_improvement', 0.0) %}

with runs as (
    select
        model_name,
        wmape_test::float8 as wmape
    from {{ source('ml', 'forecast_runs') }}
    where wmape_test is not null
      and not isnan(wmape_test::float8)
),
naive as (
    select wmape from runs where model_name = 'seasonal_naive'
),
best as (
    select min(wmape) as wmape from runs where model_name != 'seasonal_naive'
)
select
    'quality gate failed: best non-naive model does not beat seasonal naive by >= '
        || {{ min_improvement }} || ' WMAPE points' as failure,
    naive.wmape as naive_wmape,
    best.wmape as best_model_wmape
from naive
cross join best
where (naive.wmape - best.wmape) < {{ min_improvement }}
