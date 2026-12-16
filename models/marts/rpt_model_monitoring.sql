{{ config(materialized='table') }}

-- Step 8.4: model monitoring for the ACTIVELY SERVED model.
--
-- HONEST SCOPE: the dataset's history ends at the forecast horizon, so no new
-- realized actuals arrive after publication. This surface reports HISTORICAL
-- EVALUATION-WINDOW performance of the served model (its stored predictions
-- against the recorded demand) and a SIMULATED degradation signal - the
-- cumulative served WMAPE compared with the model's training-time WMAPE. It is
-- NOT live post-publication production monitoring, and the degradation flag is
-- a retraining HINT for human evaluation, not an automated trigger.
--
-- Degradation definition: cumulative served WMAPE (percent, test window,
-- volume-weighted) exceeds training_wmape x (1 + 0.25). Months without
-- accuracy rows are absent; the flag is NULL while the cumulative denominator
-- is zero.

with active as (
    select run_id, model_name from {{ ref('int_active_model_run') }}
),
accuracy as (
    select
        a.month,
        a.actual_demand,
        a.predicted_demand,
        a.abs_error
    from {{ ref('fct_forecast_accuracy_monthly') }} a
    join active
        on a.run_id = active.run_id
       and a.model_name = active.model_name
),
registry as (
    select
        run_id,
        model_name,
        wmape_test as training_wmape,
        fva as training_fva,
        registered_at as promoted_at
    from {{ ref('stg_ml__model_registry') }}
    where status = 'active'
),
served as (
    select
        a.month,
        a.actual_demand,
        a.predicted_demand,
        a.abs_error,
        sum(a.abs_error) over () as cumulative_abs_error,
        sum(a.actual_demand) over () as cumulative_actual
    from accuracy a
)
select
    s.month,
    s.actual_demand,
    s.predicted_demand,
    s.abs_error,
    100.0 * s.cumulative_abs_error / nullif(s.cumulative_actual, 0) as served_wmape_to_date,
    r.training_wmape,
    r.training_fva,
    r.promoted_at,
    case
        when nullif(s.cumulative_actual, 0) is null then null
        when 100.0 * s.cumulative_abs_error / s.cumulative_actual
             > r.training_wmape * 1.25
        then true
        else false
    end as degradation_flag
from served s
cross join registry r
