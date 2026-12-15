-- Run once against the Supabase "Demand Plan" project, as a role with CREATE privilege
-- (the `postgres` role works). Idempotent.
--
-- Schemas:
--   raw_*        source data (loaded by scripts/, dbt only reads)
--   staging/intermediate/marts   dbt-managed layers
--   forecast_output              written by training/train.py, read by dbt marts
create schema if not exists raw_kaggle;
create schema if not exists raw_supply;
create schema if not exists staging;
create schema if not exists intermediate;
create schema if not exists marts;
create schema if not exists forecast_output;

-- ML handoff contract: training/train.py owns the DATA here, but the TABLES are
-- provisioned up front so `dbt build` succeeds before the first training run.
create table if not exists forecast_output.forecast_runs (
    run_id text,
    model_name text,
    trained_at timestamptz default now(),
    params text,
    wmape_train numeric,
    wmape_test numeric,
    n_train_rows bigint,
    n_test_rows bigint
);
create table if not exists forecast_output.forecast_lines (
    run_id text,
    model_name text,
    product_code text,
    target_month date,
    predicted_demand numeric,
    actual_demand numeric
);

-- Optional least-privilege role for dbt (uncomment and set a password if you
-- prefer not to use the `postgres` role):
-- create role dbt_bot login password 'change-me-strong';
-- grant usage, create on schema staging, intermediate, marts to dbt_bot;
-- grant usage on schema raw_kaggle, raw_supply, forecast_output to dbt_bot;
-- grant select on all tables in schema raw_kaggle, raw_supply, forecast_output to dbt_bot;

-- ---------------------------------------------------------------------------
-- Phase 8 operational roles (created here so they exist BEFORE the first dbt
-- build, whose grants config references them). Passwords are set at deployment
-- time (stage III) or by the ephemeral test harness - never in this file.
-- ---------------------------------------------------------------------------
do $$ begin
  if not exists (select 1 from pg_roles where rolname = 'registry_owner') then
    create role registry_owner nologin;
  end if;
  if not exists (select 1 from pg_roles where rolname = 'role_training') then
    create role role_training nologin;
  end if;
  if not exists (select 1 from pg_roles where rolname = 'role_deploy') then
    create role role_deploy nologin;
  end if;
  if not exists (select 1 from pg_roles where rolname = 'role_monitor') then
    create role role_monitor nologin;
  end if;
  if not exists (select 1 from pg_roles where rolname = 'role_reporting') then
    create role role_reporting nologin;
  end if;
end $$;
