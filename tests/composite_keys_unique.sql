-- Composite grain uniqueness for every model that claims a multi-column grain.
with violations as (
    select 'int_demand_monthly' as model_name, product_code, month
    from {{ ref('int_demand_monthly') }}
    group by product_code, month
    having count(*) > 1

    union all

    select 'int_demand_baseline', product_code, month
    from {{ ref('int_demand_baseline') }}
    group by product_code, month
    having count(*) > 1

    union all

    select 'int_features_monthly', product_code, month
    from {{ ref('int_features_monthly') }}
    group by product_code, month
    having count(*) > 1

    union all

    select 'fct_demand_monthly', product_code, month
    from {{ ref('fct_demand_monthly') }}
    group by product_code, month
    having count(*) > 1

    union all

    select 'fct_channel_supply_monthly', product_code, month
    from {{ ref('fct_channel_supply_monthly') }}
    group by product_code, month
    having count(*) > 1

    union all

    select 'fct_feature_snapshot_monthly', product_code, month
    from {{ ref('fct_feature_snapshot_monthly') }}
    group by product_code, month
    having count(*) > 1

    union all

    select 'fct_forecast_monthly', product_code, month
    from {{ ref('fct_forecast_monthly') }}
    group by run_id, model_name, product_code, month
    having count(*) > 1

    union all

    select 'fct_forecast_accuracy_monthly', product_code, month
    from {{ ref('fct_forecast_accuracy_monthly') }}
    group by run_id, model_name, product_code, month
    having count(*) > 1
)

select * from violations
