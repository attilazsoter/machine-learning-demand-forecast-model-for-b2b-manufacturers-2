-- ============================================================================
-- registry_foundation.sql — Phase 8.1: model registry database foundation
--
-- Purpose (layman's terms):
--   This file builds the "trophy cabinet" for trained models inside the warehouse:
--   a card index (model_registry) where every trained model is registered with its
--   provenance, an immutable logbook (registry_audit) of every cabinet action, and
--   a safe (model_artifacts) holding the model files themselves. Only one model can
--   ever be marked "on the shelf" (active) — the database enforces it physically.
--   Training staff can ADD cards but never change shelf labels; deployment staff can
--   change shelf labels through a controlled counter window; nobody can rewrite the
--   logbook; and published predictions for registered models become unchangeable.
--
-- Idempotent: safe to re-run. Roles are created without passwords — the deployment
-- stage (III) sets them; the ephemeral test harness sets throwaway test passwords.
-- ============================================================================

-- ---------------------------------------------------------------------------
-- 1. Roles: created in bootstrap_supabase.sql (must exist before the first dbt
--    build, whose grants config references them). This file only sets up the
--    registry objects and their ownership.
-- ---------------------------------------------------------------------------

-- ---------------------------------------------------------------------------
-- 2. Schemas (monitoring = role_monitor's read scope; created by dbt)
-- ---------------------------------------------------------------------------
create schema if not exists forecast_output;
create schema if not exists monitoring;

-- untrusted roles must never create objects in trusted schemas
revoke create on schema forecast_output from public;
revoke all on schema monitoring from public;
grant usage on schema forecast_output to registry_owner, role_training, role_deploy, role_monitor, role_reporting;
grant usage, create on schema monitoring to role_monitor;

-- ---------------------------------------------------------------------------
-- 3. Registry tables (owned by registry_owner — the trusted definer)
-- ---------------------------------------------------------------------------
create table if not exists forecast_output.model_registry (
    registry_id          bigserial primary key,
    run_id               text not null,           -- forecast_run that produced the predictions
    model_name           text not null,           -- e.g. hist_gradient_boosting
    status               text not null check (status in ('candidate','active','retired','rejected')),
    git_commit_sha       text not null,           -- code that trained the model
    training_snapshot_id text not null,           -- sha256 of the ordered feature-snapshot rows
    train_period         daterange not null,      -- locked: [2012-02-01, 2016-01-01)
    test_period          daterange not null,      -- locked: [2016-01-01, 2016-07-01)
    hyperparameters      jsonb not null,          -- model + environment parameters
    dependency_lock_sha  text not null,           -- sha256 of uv.lock (+ runtime versions inside)
    artifact             bytea,                   -- joblib bytes; NULL for legacy bootstrap rows
    artifact_sha256      text,                    -- checksum; load requires match + envelope check
    legacy               boolean not null default false,  -- true for pre-registry bootstrap rows
    wmape_test           numeric,                 -- test-window WMAPE from the run
    fva                  numeric,                 -- forecast value added vs seasonal naive
    registered_at        timestamptz not null default now(),
    approved_by          text,                    -- environment approver (may equal initiator: disclosed)
    approval_ref         text,                    -- workflow run URL
    constraint ux_registry_run_model unique (run_id, model_name),
    constraint ck_artifact_checksum check (artifact is null or artifact_sha256 is not null)
);

create table if not exists forecast_output.registry_audit (
    audit_id        bigserial primary key,
    registry_id     bigint not null,
    action          text not null check (action in ('registered','promoted','rolled_back','rejected')),
    initiated_by    text not null,               -- who dispatched the workflow
    approved_by     text,                        -- who approved the deployment (may differ)
    approval_at     timestamptz,                 -- explicit approval timestamp
    previous_status text,
    new_status      text not null,
    performed_at    timestamptz not null default now(),
    details         jsonb
);

create table if not exists forecast_output.model_artifacts (
    run_id          text not null,
    model_name      text not null,
    artifact        bytea not null,
    artifact_sha256 text not null,
    feature_list    jsonb not null,
    created_at      timestamptz not null default now(),
    primary key (run_id, model_name)
);

-- ownership: the trusted definer owns registry objects, not the migration superuser
do $$ begin
  alter table forecast_output.model_registry owner to registry_owner;
  alter table forecast_output.registry_audit owner to registry_owner;
  alter table forecast_output.model_artifacts owner to registry_owner;
end $$;

-- indexes: exactly-one-active backstop + per-run/model uniqueness + audit lookups
create unique index if not exists ux_model_registry_one_active
    on forecast_output.model_registry (status) where status = 'active';
create unique index if not exists ux_model_registry_run_model
    on forecast_output.model_registry (run_id, model_name);
create index if not exists ix_registry_audit_registry
    on forecast_output.registry_audit (registry_id);

-- registry METADATA view: full card minus the serialized artifact bytes.
-- role_deploy/role_monitor read THIS; the base table (with artifact bytes) stays
-- with registry_owner only.
create view forecast_output.v_model_registry_metadata as
select registry_id, run_id, model_name, status, git_commit_sha, training_snapshot_id,
       train_period, test_period, hyperparameters, dependency_lock_sha, legacy,
       wmape_test, fva, registered_at, approved_by, approval_ref
from forecast_output.model_registry;

-- uniqueness for published predictions (population/duplicate checks rely on this)
create unique index if not exists ux_forecast_lines_unique
    on forecast_output.forecast_lines (run_id, model_name, product_code, target_month);

-- ---------------------------------------------------------------------------
-- 4. Prediction immutability for registered runs (database-enforced)
--    Once a run/model is registered (candidate or beyond), its published
--    predictions cannot be inserted, changed or removed — by anyone, including
--    table owners, because the trigger fires regardless of role.
-- ---------------------------------------------------------------------------
create function forecast_output.forbid_registered_run_mutation() returns trigger
  security definer set search_path = pg_catalog, forecast_output, pg_temp
  language plpgsql as $$
begin
  if exists (
      select 1 from forecast_output.model_registry r
      where r.run_id = coalesce(new.run_id, old.run_id)
  ) then
      raise exception 'run "%" is registered: its published predictions are immutable',
                      coalesce(new.run_id, old.run_id);
  end if;
  return coalesce(new, old);
end $$;

drop trigger if exists trg_forecast_lines_immutable on forecast_output.forecast_lines;
create trigger trg_forecast_lines_immutable
    before insert or update or delete on forecast_output.forecast_lines
    for each row execute function forecast_output.forbid_registered_run_mutation();

drop trigger if exists trg_forecast_runs_immutable on forecast_output.forecast_runs;
create trigger trg_forecast_runs_immutable
    before insert or update or delete on forecast_output.forecast_runs
    for each row execute function forecast_output.forbid_registered_run_mutation();

-- ---------------------------------------------------------------------------
-- 5. Append-only enforcement for the audit trail
-- ---------------------------------------------------------------------------
create function forecast_output.forbid_audit_mutation() returns trigger
  language plpgsql as $$
begin
  raise exception 'registry_audit is append-only';
end $$;

drop trigger if exists trg_audit_immutable on forecast_output.registry_audit;
create trigger trg_audit_immutable
    before update or delete on forecast_output.registry_audit
    for each row execute function forecast_output.forbid_audit_mutation();

-- ---------------------------------------------------------------------------
-- 4b. TRUNCATE safeguards (statement-level; row triggers do not fire on TRUNCATE)
--     Operational roles additionally have TRUNCATE revoked at grant level, so the
--     denial is dual-layer: grant first, trigger second.
--     Privileged administrators can bypass triggers via DISABLE TRIGGER / session
--     replication role — that is the documented owner-vs-operational distinction,
--     not a vulnerability in the operational permission model.
-- ---------------------------------------------------------------------------
create function forecast_output.forbid_registered_truncate() returns trigger
  security definer set search_path = pg_catalog, forecast_output, pg_temp
  language plpgsql as $$
begin
    if exists (select 1 from forecast_output.model_registry) then
        raise exception 'TRUNCATE refused: registered predictions are immutable';
    end if;
    return null;
end $$;

create function forecast_output.forbid_audit_truncate() returns trigger
  language plpgsql as $$
begin
    raise exception 'TRUNCATE refused: the registry audit trail is append-only';
end $$;

drop trigger if exists trg_forecast_lines_no_truncate on forecast_output.forecast_lines;
create trigger trg_forecast_lines_no_truncate
    before truncate on forecast_output.forecast_lines
    for each statement execute function forecast_output.forbid_registered_truncate();

drop trigger if exists trg_forecast_runs_no_truncate on forecast_output.forecast_runs;
create trigger trg_forecast_runs_no_truncate
    before truncate on forecast_output.forecast_runs
    for each statement execute function forecast_output.forbid_registered_truncate();

drop trigger if exists trg_audit_no_truncate on forecast_output.registry_audit;
create trigger trg_audit_no_truncate
    before truncate on forecast_output.registry_audit
    for each statement execute function forecast_output.forbid_audit_truncate();

-- ---------------------------------------------------------------------------
-- 6. Controlled mutation functions (SECURITY DEFINER, hardened)
--    - owned by registry_owner (a non-login role that owns the tables)
--    - search_path pinned: pg_catalog first, then our schema, pg_temp LAST
--      (prevents temp-object hijacking)
--    - all object references fully qualified
--    - EXECUTE revoked from PUBLIC; granted per operational role
-- ---------------------------------------------------------------------------

-- 6a. register_candidate — training registers a candidate (the ONLY registry
--     mutation role_training can reach; it can never set status='active')
create function forecast_output.register_candidate(
    p_run_id               text,
    p_model_name           text,
    p_git_commit_sha       text,
    p_training_snapshot_id text,
    p_train_start          date,
    p_train_end            date,
    p_test_start           date,
    p_test_end             date,
    p_hyperparameters      jsonb,
    p_dependency_lock_sha  text,
    p_wmape_test           numeric,
    p_fva                  numeric,
    p_initiated_by         text
) returns bigint
  security definer set search_path = pg_catalog, forecast_output, pg_temp
  language plpgsql as $$
declare
    v_registry_id bigint;
begin
    -- race-proof sealing: block concurrent prediction writers while registration
    -- checks and commits, so a run cannot gain predictions after its registration
    -- commits (share row exclusive: blocks writes, allows reads)
    lock table forecast_output.forecast_lines, forecast_output.forecast_runs
        in share row exclusive mode;

    -- the run must have published predictions and lines
    if not exists (
        select 1 from forecast_output.forecast_runs fr
        where fr.run_id = p_run_id and fr.model_name = p_model_name
    ) or not exists (
        select 1 from forecast_output.forecast_lines fl
        where fl.run_id = p_run_id and fl.model_name = p_model_name
    ) then
        raise exception 'cannot register: no published predictions for run % model %',
                        p_run_id, p_model_name;
    end if;

    insert into forecast_output.model_registry (
        run_id, model_name, status, git_commit_sha, training_snapshot_id,
        train_period, test_period, hyperparameters, dependency_lock_sha,
        wmape_test, fva
    ) values (
        p_run_id, p_model_name, 'candidate', p_git_commit_sha, p_training_snapshot_id,
        daterange(p_train_start, p_train_end + 1, '[)'),
        daterange(p_test_start,  p_test_end  + 1, '[)'),
        p_hyperparameters, p_dependency_lock_sha,
        p_wmape_test, p_fva
    )
    returning registry_id into v_registry_id;

    insert into forecast_output.registry_audit (
        registry_id, action, initiated_by, previous_status, new_status
    ) values (
        v_registry_id, 'registered', p_initiated_by, null, 'candidate'
    );
    return v_registry_id;
end $$;

-- 6b. promote_candidate — deployment promotes a candidate to active.
--     Champion-challenger + naive gates, population equality, serialization via a
--     transaction-scoped advisory lock, and exactly-one-active verification.
--     Failure injection for testing the transactional rollback lives in the
--     ephemeral test harness only (a test-only audit trigger), never here.
create function forecast_output.promote_candidate(
    p_registry_id            bigint,
    p_initiated_by           text,
    p_approved_by            text,
    p_approval_at            timestamptz default now(),
    p_min_improvement        numeric default 1.0
) returns text
  security definer set search_path = pg_catalog, forecast_output, pg_temp
  language plpgsql as $$
declare
    v_status        text;
    v_run_id        text;
    v_model_name    text;
    v_wmape         numeric;
    v_active_id     bigint;
    v_active_run    text;
    v_active_model  text;
    v_active_wmape  numeric;
    v_naive_wmape   numeric;
    v_count         integer;
begin
    -- serialize concurrent promotions/rollbacks
    perform pg_advisory_xact_lock(hashtext('forecast_output.model_registry'));

    -- race-proof sealing: block concurrent prediction writers while the registry
    -- state is checked and committed, so a run cannot gain predictions after its
    -- registration commits (share row exclusive: blocks writes, allows reads)
    lock table forecast_output.forecast_lines, forecast_output.forecast_runs
        in share row exclusive mode;

    select status, run_id, model_name, wmape_test
      into v_status, v_run_id, v_model_name, v_wmape
    from forecast_output.model_registry
    where registry_id = p_registry_id;
    if not found or v_status is distinct from 'candidate' then
        raise exception 'registry_id % is not a candidate (status: %)',
                        p_registry_id, coalesce(v_status, 'missing');
    end if;

    select wmape_test::text::float8 into v_naive_wmape
    from forecast_output.forecast_runs
    where run_id = v_run_id and model_name = 'seasonal_naive';
    if v_naive_wmape is null or v_naive_wmape <> v_naive_wmape then
        raise exception 'naive baseline metric missing for run %', v_run_id;
    end if;
    if (v_naive_wmape - v_wmape) < p_min_improvement then
        raise exception 'quality gate failed: candidate WMAPE % does not beat naive % by >= %',
                        v_wmape, v_naive_wmape, p_min_improvement;
    end if;

    select registry_id, run_id, model_name, wmape_test
      into v_active_id, v_active_run, v_active_model, v_active_wmape
    from forecast_output.model_registry where status = 'active';

    -- champion-challenger: an inferior candidate is never promoted
    if v_active_id is not null and v_wmape >= v_active_wmape then
        raise exception 'champion-challenger: candidate WMAPE % does not beat active champion % (%)',
                        v_wmape, v_active_model, v_active_wmape;
    end if;

    -- evaluation-population equality: candidate and champion must be scored on the
    -- SAME product/month keys within the overlapping test window
    if v_active_id is not null then
        if exists (
            (select product_code, target_month from forecast_output.forecast_lines
              where run_id = v_run_id and model_name = v_model_name
               and target_month between lower((select test_period from forecast_output.model_registry where registry_id = v_active_id))
                                   and upper((select test_period from forecast_output.model_registry where registry_id = v_active_id)) - 1
             except
            select product_code, target_month from forecast_output.forecast_lines
              where run_id = v_active_run and model_name = v_active_model
               and target_month between lower((select test_period from forecast_output.model_registry where registry_id = v_active_id))
                                   and upper((select test_period from forecast_output.model_registry where registry_id = v_active_id)) - 1)
            union all
            (select product_code, target_month from forecast_output.forecast_lines
              where run_id = v_active_run and model_name = v_active_model
               and target_month between lower((select test_period from forecast_output.model_registry where registry_id = v_active_id))
                                   and upper((select test_period from forecast_output.model_registry where registry_id = v_active_id)) - 1
             except
            select product_code, target_month from forecast_output.forecast_lines
              where run_id = v_run_id and model_name = v_model_name
               and target_month between lower((select test_period from forecast_output.model_registry where registry_id = v_active_id))
                                   and upper((select test_period from forecast_output.model_registry where registry_id = v_active_id)) - 1)
        ) then
            raise exception 'evaluation populations differ between candidate and champion';
        end if;
    end if;

    -- retire the incumbent (if any), then activate the candidate
    if v_active_id is not null then
        update forecast_output.model_registry set status = 'retired'
        where registry_id = v_active_id and status = 'active';
        if not found then raise exception 'incumbent retirement failed'; end if;
    end if;

    update forecast_output.model_registry
       set status = 'active', approved_by = p_approved_by, approval_ref = coalesce(approval_ref, '')
     where registry_id = p_registry_id and status = 'candidate';
    if not found then raise exception 'candidate activation failed'; end if;

    select count(*) into v_count from forecast_output.model_registry where status = 'active';
    if v_count <> 1 then
        raise exception 'exactly-one-active violated: % active models', v_count;
    end if;

    insert into forecast_output.registry_audit (
        registry_id, action, initiated_by, approved_by, approval_at,
        previous_status, new_status,
        details
    ) values (
        p_registry_id, 'promoted', p_initiated_by, p_approved_by, p_approval_at,
        'candidate', 'active',
        jsonb_build_object('naive_wmape', v_naive_wmape, 'candidate_wmape', v_wmape,
                           'champion_wmape', v_active_wmape,
                           'champion_registry_id', v_active_id)
    );
    return format('promoted registry %s to active', p_registry_id);
end $$;

-- 6c. rollback_model — deployment rolls back to a previously approved (retired)
--     model. Serves stored predictions; the horizon must cover the currently
--     served months.
create function forecast_output.rollback_model(
    p_registry_id  bigint,
    p_initiated_by text,
    p_approved_by  text,
    p_approval_at  timestamptz default now()
) returns text
  security definer set search_path = pg_catalog, forecast_output, pg_temp
  language plpgsql as $$
declare
    v_target_status text;
    v_target_run    text;
    v_target_model  text;
    v_active_id     bigint;
    v_active_run    text;
    v_active_model  text;
    v_count         integer;
begin
    perform pg_advisory_xact_lock(hashtext('forecast_output.model_registry'));

    select status, run_id, model_name into v_target_status, v_target_run, v_target_model
    from forecast_output.model_registry where registry_id = p_registry_id;
    if not found or v_target_status is distinct from 'retired' then
        raise exception 'rollback target % is not a retired model (status: %)',
                        p_registry_id, coalesce(v_target_status, 'missing');
    end if;

    select registry_id, run_id, model_name into v_active_id, v_active_run, v_active_model
    from forecast_output.model_registry where status = 'active';
    if v_active_id is null then
        raise exception 'nothing to roll back: no active model';
    end if;

    -- horizon compatibility: the rollback target must cover every month the
    -- active model currently serves
    if exists (
        select target_month from forecast_output.forecast_lines
         where run_id = v_active_run and model_name = v_active_model
        except
        select target_month from forecast_output.forecast_lines
         where run_id = v_target_run and model_name = v_target_model
    ) then
        raise exception 'rollback horizon incompatible: target does not cover the served months';
    end if;

    update forecast_output.model_registry set status = 'retired'
     where registry_id = v_active_id and status = 'active';
    if not found then raise exception 'incumbent retirement failed'; end if;

    update forecast_output.model_registry set status = 'active',
           approved_by = p_approved_by, approval_ref = coalesce(approval_ref, '')
     where registry_id = p_registry_id and status = 'retired';
    if not found then raise exception 'rollback activation failed'; end if;

    select count(*) into v_count from forecast_output.model_registry where status = 'active';
    if v_count <> 1 then
        raise exception 'exactly-one-active violated: % active models', v_count;
    end if;

    insert into forecast_output.registry_audit (
        registry_id, action, initiated_by, approved_by, approval_at,
        previous_status, new_status
    ) values (
        v_active_id, 'rolled_back', p_initiated_by, p_approved_by, p_approval_at,
        'active', 'retired'
    );
    insert into forecast_output.registry_audit (
        registry_id, action, initiated_by, approved_by, approval_at,
        previous_status, new_status
    ) values (
        p_registry_id, 'promoted', p_initiated_by, p_approved_by, p_approval_at,
        'retired', 'active'
    );
    return format('rolled back to registry %s', p_registry_id);
end $$;

-- 6d. reject_candidate — deployment marks a candidate rejected (terminal)
create function forecast_output.reject_candidate(
    p_registry_id  bigint,
    p_reason       text,
    p_initiated_by text
) returns text
  security definer set search_path = pg_catalog, forecast_output, pg_temp
  language plpgsql as $$
begin
    perform pg_advisory_xact_lock(hashtext('forecast_output.model_registry'));
    update forecast_output.model_registry set status = 'rejected'
     where registry_id = p_registry_id and status = 'candidate';
    if not found then
        raise exception 'registry_id % is not a candidate', p_registry_id;
    end if;
    insert into forecast_output.registry_audit (
        registry_id, action, initiated_by, previous_status, new_status, details
    ) values (
        p_registry_id, 'rejected', p_initiated_by, 'candidate', 'rejected',
        jsonb_build_object('reason', p_reason)
    );
    return format('rejected registry %s', p_registry_id);
end $$;

-- ---------------------------------------------------------------------------
-- 7. Grants (least privilege; PUBLIC revoked everywhere)
-- ---------------------------------------------------------------------------
revoke all on schema forecast_output from public;
revoke all on schema monitoring from public;

revoke execute on all functions in schema forecast_output from public;
alter default privileges for role registry_owner in schema forecast_output
    revoke execute on functions from public;

grant execute on function forecast_output.register_candidate(
    text, text, text, text, date, date, date, date, jsonb, text, numeric, numeric, text)
    to role_training;
grant execute on function forecast_output.promote_candidate(bigint, text, text, timestamptz, numeric)
    to role_deploy;
grant execute on function forecast_output.rollback_model(bigint, text, text, timestamptz)
    to role_deploy;
grant execute on function forecast_output.reject_candidate(bigint, text, text)
    to role_deploy;

-- TRUNCATE explicitly revoked from every operational role (dual-layer with the
-- statement triggers above; privileged administrators remain a separate, documented
-- capability — they can bypass triggers via session replication role)
revoke truncate on forecast_output.forecast_lines,
                  forecast_output.forecast_runs,
                  forecast_output.model_registry,
                  forecast_output.registry_audit,
                  forecast_output.model_artifacts
    from role_training, role_deploy, role_monitor, role_reporting, public;

-- read scopes:
--   role_training : the feature snapshot it trains on + its own published outputs
--   role_deploy   : registry METADATA view (no artifact bytes) + published runs
--   role_monitor  : registry METADATA view + marts (metrics inputs) — no artifact bytes
--   role_reporting: marts only
grant select on forecast_output.v_model_registry_metadata to role_deploy, role_monitor;
grant select on forecast_output.forecast_runs, forecast_output.registry_audit
    to role_deploy, role_monitor, role_reporting;
-- marts SELECT grants are managed by dbt itself (+grants config in
-- dbt_project.yml), re-applied on every build — do not grant them here, because
-- dbt recreates those tables on every run and would drop external ACLs

-- serialized model bytes are readable by NOBODY except registry_owner
revoke select on forecast_output.model_artifacts from public;
revoke select on forecast_output.model_registry from role_deploy, role_monitor, role_reporting;

-- schema USAGE is not granted to PUBLIC by default on user-created schemas (PG 17):
-- the roles need it to reach the dbt-created tables (dbt re-applies TABLE grants on
-- every build, but schema USAGE persists here because dbt never drops schemas)
grant usage on schema intermediate to role_training;
grant usage on schema marts to role_training, role_monitor, role_reporting, role_deploy;

grant insert on forecast_output.forecast_runs, forecast_output.forecast_lines
    to role_training;
-- training may READ its own published outputs (e.g. to verify a run before
-- registering it) - read-only, and mutations stay blocked by grants + triggers
grant select on forecast_output.forecast_runs, forecast_output.forecast_lines
    to role_training;

-- role_monitor may create ONLY in the monitoring schema (write-scoped sandbox);
-- negative tests prove it cannot write production schemas
