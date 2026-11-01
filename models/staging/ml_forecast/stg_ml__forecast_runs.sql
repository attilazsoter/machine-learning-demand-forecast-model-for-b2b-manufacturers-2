with source as (
    select * from {{ source('ml', 'forecast_runs') }}
)
select
    run_id,
    model_name,
    trained_at::timestamptz as trained_at,
    params,
    wmape_train::numeric as wmape_train,
    wmape_test::numeric as wmape_test,
    n_train_rows::bigint as n_train_rows,
    n_test_rows::bigint as n_test_rows
from source
