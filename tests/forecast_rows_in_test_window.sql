-- Every published prediction must target a month inside the locked design windows
-- (train: 2012-02..2015-12, test: 2016-01..2016-06) - nothing may reach beyond the
-- locked test horizon. Train-window predictions are intentional: they produce
-- wmape_train. Additionally each model must cover exactly the snapshot's test rows.
with violations as (
    select
        'prediction_outside_locked_windows' as check_name,
        model_name,
        month::text as detail
    from {{ ref('fct_forecast_monthly') }}
    where month < date '2012-02-01'
       or month > date '2016-06-01'

    union all

    select
        'test_window_coverage_mismatch' as check_name,
        model_name,
        'got ' || n || ' test-window rows, expected ' || n_test
    from (
        select run_id, model_name, count(*) as n
        from {{ ref('fct_forecast_monthly') }}
        where month between date '2016-01-01' and date '2016-06-01'
        group by run_id, model_name
    ) per_model
    cross join (
        select count(*) as n_test
        from {{ ref('fct_feature_snapshot_monthly') }}
        where dataset_split = 'test'
    ) t
    where per_model.n <> t.n_test
)

select * from violations
