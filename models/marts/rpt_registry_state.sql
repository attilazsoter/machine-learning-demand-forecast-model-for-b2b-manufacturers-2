{{ config(materialized='table') }}

-- Step 8.4: the model registry's reporting cards - the lifecycle state of every
-- registered model for Power BI. Reads ONLY the sanctioned metadata view:
-- no artifact bytes, no credentials, no base-table access.
select
    registry_id,
    run_id,
    model_name,
    status,
    git_commit_sha,
    git_dirty,
    generator_version,
    wmape_test,
    fva,
    registered_at,
    legacy
from {{ ref('stg_ml__model_registry') }}
