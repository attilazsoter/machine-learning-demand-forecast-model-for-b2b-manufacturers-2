{{ config(materialized='table') }}

-- Step 8.3: the ACTIVE registry identity (run_id + model_name), the single
-- source of truth for serving. Read through v_model_registry_metadata (least
-- privilege: no direct registry-table access for the transformation layer).
-- At most one active model exists - enforced by the database's partial unique
-- index; a violation here must FAIL loudly, not be silently deduplicated.
-- Zero rows (no active model) legitimately yields empty serving: there is no
-- fallback to candidates or to the latest published run.
--
-- Materialized as a TABLE so ONE coordinated rebuild freezes the selection for
-- both reporting chains and the production mart.
select
    run_id,
    model_name
from {{ ref('stg_ml__model_registry') }}
where status = 'active'
