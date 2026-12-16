select
    registry_id,
    run_id,
    model_name,
    status,
    git_commit_sha,
    training_snapshot_id,
    train_period,
    test_period,
    dependency_lock_sha,
    git_dirty,
    generator_version,
    wmape_test,
    fva,
    legacy,
    registered_at
from {{ source('ml', 'v_model_registry_metadata') }}
