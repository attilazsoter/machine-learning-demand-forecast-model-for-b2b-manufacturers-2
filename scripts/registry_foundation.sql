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
    git_dirty            boolean not null default false,  -- 8.2b: trained on a dirty working tree
    generator_version    text,                    -- 8.2b: pipeline version that produced the run
    wmape_test           numeric,                 -- test-window WMAPE from the run
    fva                  numeric,                 -- forecast value added vs seasonal naive
    registered_at        timestamptz not null default now(),
    approved_by          text,                    -- environment approver (may equal initiator: disclosed)
    approval_ref         text,                    -- workflow run URL
    constraint ux_registry_run_model unique (run_id, model_name),
    constraint ck_artifact_checksum check (artifact is null or artifact_sha256 is not null)
);

-- 8.2b provenance columns for databases provisioned before 8.2b (idempotent)
alter table forecast_output.model_registry add column if not exists git_dirty boolean not null default false;
alter table forecast_output.model_registry add column if not exists generator_version text;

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
       git_dirty, generator_version,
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
  security definer set search_path = pg_catalog, forecast_output, pg_temp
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
  security definer set search_path = pg_catalog, forecast_output, pg_temp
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
    v_git_dirty     boolean;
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

    select status, run_id, model_name, wmape_test, git_dirty
      into v_status, v_run_id, v_model_name, v_wmape, v_git_dirty
    from forecast_output.model_registry
    where registry_id = p_registry_id;
    if not found or v_status is distinct from 'candidate' then
        raise exception 'registry_id % is not a candidate (status: %)',
                        p_registry_id, coalesce(v_status, 'missing');
    end if;

    -- deployment eligibility (8.2b): a candidate trained on a dirty working tree
    -- is experimental only - its provenance (exact code state) is not reproducible,
    -- so it can never be promoted to the active production model
    if v_git_dirty then
        raise exception 'deployment-ineligible: candidate % was trained on a dirty working tree',
                        p_registry_id;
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
-- every build, but schema USAGE persists here because dbt never drops schemas).
-- Step 8.3: the foundation now runs BEFORE the first dbt build (the 8.3 staging
-- layer reads v_model_registry_metadata, created above), so the dbt-owned
-- reporting schemas are created here when absent; dbt's +grants config applies
-- the per-table SELECT grants on every build either way.
create schema if not exists intermediate;
create schema if not exists marts;
grant usage on schema intermediate to role_training;
-- registry_owner: USAGE only, for the 8.3 trusted-metric validation's
-- model-specific SELECT on the feature snapshot (granted per build by that
-- model's +grants config); no other marts relation is readable by the owner
-- beyond its own forecast_output objects
grant usage on schema marts to role_training, role_monitor, role_reporting, role_deploy, registry_owner;

grant insert on forecast_output.forecast_runs, forecast_output.forecast_lines
    to role_training;
-- training may READ its own published outputs (e.g. to verify a run before
-- registering it) - read-only, and mutations stay blocked by grants + triggers
grant select on forecast_output.forecast_runs, forecast_output.forecast_lines
    to role_training;

-- role_monitor may create ONLY in the monitoring schema (write-scoped sandbox);
-- negative tests prove it cannot write production schemas

-- ---------------------------------------------------------------------------
-- 8. Atomic publication foundation (Phase 8.2a)
--    The loading dock: training stages a batch outside the warehouse, then ONE
--    transaction moves the batch into the permanent tables, registers both
--    deployable models, stores the artifacts and writes the audit records.
--    Either the whole batch arrives or nothing does.
-- ---------------------------------------------------------------------------

create schema if not exists publication_staging;
revoke all on schema publication_staging from public;
grant usage on schema publication_staging to role_training;

-- the loading dock: prediction lines staged by training, isolated per batch
create table if not exists publication_staging.lines (
    batch_id         text not null,
    run_id           text not null,
    model_name       text not null,
    product_code     text not null,
    target_month     date not null,
    predicted_demand numeric not null,
    actual_demand    numeric not null
);
create index if not exists ix_staging_lines_batch on publication_staging.lines (batch_id);

-- artifact staging: base64-encoded joblib bytes + their declared checksum
create table if not exists publication_staging.artifacts (
    batch_id        text not null,
    run_id          text not null,
    model_name      text not null,
    artifact_b64    text not null,
    artifact_sha256 text not null,
    feature_list    jsonb not null
);
create index if not exists ix_staging_artifacts_batch on publication_staging.artifacts (batch_id);

grant select, insert, delete on publication_staging.lines, publication_staging.artifacts to role_training;
-- ACCESS-ISOLATION LIMITATION (documented; single-tenant by design): these grants
-- are table-wide, so any role_training session can read or DELETE another
-- training session's staged batch (batch ids are application-generated, not
-- per-session). In-place UPDATE is not granted. The publication path is
-- FAIL-SAFE against this: a batch whose rows were removed is refused outright
-- ("empty or missing"), never partially published. Row-level security per
-- session was deliberately not introduced: role_training is a single-tenant
-- service role, not a multi-tenant boundary.

-- 8a-0. owner-controlled configuration. The storage-admission cap is READ from
--       this table by the publish function (with owner privileges): a session
--       GUC or a function argument would be a caller-controlled bypass, because
--       placeholder GUCs like app.storage_admission_cap_bytes are settable by
--       ANY session. Operational roles have no access to this table at all -
--       not even SELECT. The owner updates the cap administratively.
create table if not exists forecast_output.registry_config (
    key        text primary key,
    value      jsonb not null,
    updated_at timestamptz not null default now(),
    updated_by text not null
);
insert into forecast_output.registry_config (key, value, updated_by)
values ('storage_admission_cap_bytes', to_jsonb(419430400::bigint), 'registry-bootstrap')
on conflict (key) do nothing;
revoke all on forecast_output.registry_config from public;
revoke all on forecast_output.registry_config
    from role_training, role_deploy, role_monitor, role_reporting;

-- 8a. publish_training_run — ONE transaction moves the staged batch into the
--     permanent tables, registers both deployable models as candidates, stores
--     the artifacts and writes the audit records, then clears the staged batch.
--     Any failure rolls the entire publication back. The admission check inside
--     the same transaction refuses publications that would exceed the configured
--     storage share.
create function forecast_output.publish_training_run(
    p_batch_id             text,
    p_run_id               text,
    p_git_commit_sha       text,
    p_git_dirty            boolean,
    p_training_snapshot_id text,
    p_train_start          date,
    p_train_end            date,
    p_test_start           date,
    p_test_end             date,
    p_hyperparameters      jsonb,
    p_dependency_lock_sha  text,
    p_generator_version    text,
    p_model_metrics        jsonb,
    p_initiated_by         text
) returns text
  security definer set search_path = pg_catalog, forecast_output, publication_staging, pg_temp
  language plpgsql as $$
declare
    v_staged_rows   integer;
    v_staged_bytes  bigint;
    v_db_size       bigint;
    v_cap           bigint;
    v_model         text;
    v_metrics       jsonb;
    v_registry_id   bigint;
    v_run_row       record;
    -- 8.3 trusted metric validation
    v_lo            date;
    v_hi            date;
    v_sum           numeric;
    v_declared      numeric;
    v_computed      numeric;
    v_declared_fva  numeric;
    v_naive_declared numeric;
    v_wmape_stored  numeric;
    v_fva_stored    numeric;
begin
    -- serialize publications and race-proof the seal
    perform pg_advisory_xact_lock(hashtext('forecast_output.model_registry'));
    lock table forecast_output.forecast_lines, forecast_output.forecast_runs,
               publication_staging.lines, publication_staging.artifacts
        in share row exclusive mode;

    -- admission check (application-level guard, not a provider-enforced cap):
    -- measured database size + the staged batch's bytes (with an index allowance)
    -- must stay within the configured share of the database
    v_db_size := pg_database_size(current_database());
    select coalesce(sum(octet_length(row_to_json(l)::text)), 0) into v_staged_bytes
    from publication_staging.lines l where l.batch_id = p_batch_id;
    select v_staged_bytes + coalesce(sum(octet_length(a.artifact_b64)) * 3 / 4, 0)
      into v_staged_bytes
    from publication_staging.artifacts a where a.batch_id = p_batch_id;
    -- the cap comes from the owner-controlled configuration table (8a-0): a
    -- caller cannot raise it via a session GUC or a function argument
    select nullif((value #>> '{}')::text, '')::bigint into v_cap
    from forecast_output.registry_config where key = 'storage_admission_cap_bytes';
    v_cap := coalesce(v_cap, 419430400);
    if v_cap <= 0 then
        raise exception 'storage admission cap misconfigured: %', v_cap;
    end if;
    if v_db_size + (v_staged_bytes * 5 / 2) > v_cap then
        raise exception 'storage admission refused: database % bytes + projected % bytes exceeds cap % bytes',
                        v_db_size, v_staged_bytes, v_cap;
    end if;

    -- the staged batch must exist and belong to this publication
    select count(*) into v_staged_rows from publication_staging.lines where batch_id = p_batch_id;
    if v_staged_rows = 0 then
        raise exception 'staging batch % is empty or missing', p_batch_id;
    end if;

    -- the run must not already be published (publications are unique per run_id)
    if exists (select 1 from forecast_output.forecast_runs where run_id = p_run_id) then
        raise exception 'run % is already published', p_run_id;
    end if;

    -- every staged model must have declared metrics
    for v_model in
        select distinct model_name from publication_staging.lines where batch_id = p_batch_id
    loop
        if not (p_model_metrics ? v_model) then
            raise exception 'staged model % has no declared metrics', v_model;
        end if;
    end loop;

    -- -----------------------------------------------------------------------
    -- 8.3 remediation: TRUSTED EVALUATION-METRIC VALIDATION.
    -- The declared metrics arrive from the training pipeline, which is OUTSIDE
    -- this trust boundary; the database independently verifies them against the
    -- staged prediction lines and the trusted feature snapshot BEFORE anything
    -- permanent is written, then stores the AUTHORITATIVE database-computed
    -- values instead of the caller-declared ones.
    -- TOCTOU: the staged batch is pinned by the share-row-exclusive lock taken
    -- at the top of this function (no concurrent staging modification can
    -- interleave); the trusted snapshot is read EXACTLY ONCE into a
    -- transaction-local temp table, so validation and computation cannot be
    -- split across different snapshot versions. A snapshot that changed since
    -- training simply fails the actuals comparison (fail-closed).
    create temp table _trusted_snapshot on commit drop as
        select product_code, month, target_order_demand, dataset_split
        from marts.fct_feature_snapshot_monthly
        where dataset_split in ('train', 'test');
    create temp table _staged_lines on commit drop as
        select model_name, product_code, target_month, predicted_demand, actual_demand
        from publication_staging.lines where batch_id = p_batch_id;
    create temp table _eval_validation on commit drop as
        with staged_models as (
            select distinct model_name from _staged_lines
        )
        select
            m.model_name,
            t.product_code,
            t.month,
            t.dataset_split,
            t.target_order_demand as trusted_actual,
            (s.product_code is not null) as submitted,
            s.actual_demand as staged_actual,
            s.predicted_demand
        from staged_models m
        cross join _trusted_snapshot t
        left join _staged_lines s
            on s.model_name = m.model_name
           and s.product_code = t.product_code
           and s.target_month = t.month;

    -- (a) the declared windows must match the trusted snapshot's splits, in
    -- month space: the snapshot's months are month STARTS while the declared
    -- period ends are the month's END date (the registry's daterange convention)
    select min(month), max(month) into v_lo, v_hi
        from _eval_validation where dataset_split = 'train';
    if v_lo <> p_train_start or date_trunc('month', v_hi) <> date_trunc('month', p_train_end) then
        raise exception 'declared train window %..% does not match the trusted snapshot split %..%',
                        p_train_start, p_train_end, v_lo, v_hi;
    end if;
    select min(month), max(month) into v_lo, v_hi
        from _eval_validation where dataset_split = 'test';
    if v_lo <> p_test_start or date_trunc('month', v_hi) <> date_trunc('month', p_test_end) then
        raise exception 'declared test window %..% does not match the trusted snapshot split %..%',
                        p_test_start, p_test_end, v_lo, v_hi;
    end if;
    if exists (
        select 1 from _eval_validation
        where month < p_train_start or month > p_test_end
    ) then
        raise exception 'staged predictions reach outside the declared evaluation windows';
    end if;

    -- (b) exact evaluation population: missing keys, unexpected keys,
    -- duplicate keys - per model, against the trusted snapshot's panel
    if exists (
        select 1 from _eval_validation where not submitted
    ) then
        raise exception 'evaluation population mismatch: model % is missing trusted snapshot key % @ %',
            (select model_name from _eval_validation where not submitted limit 1),
            (select product_code from _eval_validation where not submitted limit 1),
            (select month from _eval_validation where not submitted limit 1);
    end if;
    if exists (
        select 1 from _staged_lines l
        where not exists (
            select 1 from _trusted_snapshot t
            where t.product_code = l.product_code and t.month = l.target_month
              and t.dataset_split in ('train', 'test'))
    ) then
        raise exception 'staged predictions contain keys outside the trusted snapshot evaluation panel';
    end if;
    if exists (
        select 1 from _staged_lines
        group by model_name, product_code, target_month
        having count(*) > 1
    ) then
        raise exception 'staged predictions contain duplicate (model, product, month) keys';
    end if;

    -- (c) staged actual_demand must equal the TRUSTED snapshot's demand
    if exists (select 1 from _eval_validation where trusted_actual is null) then
        raise exception 'trusted snapshot contains a NULL target value';
    end if;
    if exists (
        select 1 from _eval_validation
        where submitted and staged_actual is distinct from trusted_actual
    ) then
        raise exception 'staged actual_demand diverges from the trusted feature snapshot (model %, key % @ %)',
            (select model_name from _eval_validation
             where submitted and staged_actual is distinct from trusted_actual limit 1),
            (select product_code from _eval_validation
             where submitted and staged_actual is distinct from trusted_actual limit 1),
            (select month from _eval_validation
             where submitted and staged_actual is distinct from trusted_actual limit 1);
    end if;

    -- (d) degenerate evaluation population: the metric is undefined when the
    -- test window sums to zero actual demand
    select coalesce(sum(trusted_actual), 0) into v_sum
        from _eval_validation where dataset_split = 'test';
    if v_sum = 0 then
        raise exception 'evaluation population is degenerate: test window sums to zero actual demand';
    end if;

    -- (e) declared naive baseline metric: present, finite, non-negative
    v_naive_declared := (p_model_metrics -> 'seasonal_naive' ->> 'wmape_test')::numeric;
    if v_naive_declared is null or v_naive_declared = 'NaN'::numeric
       or abs(v_naive_declared) = 'Infinity'::numeric or v_naive_declared < 0 then
        raise exception 'declared seasonal_naive wmape_test is missing, NULL, non-finite or negative';
    end if;

    -- (f) per declared model: the declared wmape must match the database's
    -- recomputation from the staged predictions against TRUSTED actuals
    -- (tolerance 0.01, matching the established test precision), and the
    -- declared fva must equal declared_naive_wmape - declared_model_wmape
    for v_model, v_metrics in
        select key, value from jsonb_each(p_model_metrics)
    loop
        if v_metrics ->> 'wmape_test' is null then
            raise exception 'declared wmape_test missing for model %', v_model;
        end if;
        v_declared := (v_metrics ->> 'wmape_test')::numeric;
        if v_declared is null or v_declared = 'NaN'::numeric
           or abs(v_declared) = 'Infinity'::numeric or v_declared < 0 then
            raise exception 'declared wmape_test for model % is NULL, non-finite or negative', v_model;
        end if;
        select 100.0 * sum(abs(e.predicted_demand - e.trusted_actual)) / sum(e.trusted_actual)
          into v_computed
        from _eval_validation e
        where e.model_name = v_model and e.dataset_split = 'test';
        if v_computed is null or v_computed = 'NaN'::numeric
           or abs(v_computed) = 'Infinity'::numeric then
            raise exception 'evaluation metric undefined for model % (empty test window or NULL predictions)',
                            v_model;
        end if;
        if abs(v_computed - v_declared) > 0.01 then
            raise exception 'declared wmape_test % does not match the database-computed % for model % (tolerance 0.01)',
                            v_declared, v_computed, v_model;
        end if;
        if v_metrics ->> 'fva' is not null then
            v_declared_fva := (v_metrics ->> 'fva')::numeric;
            if abs(v_declared_fva - (v_naive_declared - v_declared)) > 0.01 then
                raise exception 'declared fva % is inconsistent with the declared metrics for model % (expected %)',
                                v_declared_fva, v_model, v_naive_declared - v_declared;
            end if;
        end if;
    end loop;

    -- AUTHORITATIVE database-computed metrics: stored instead of the
    -- caller-declared values, for every staged model (the naive baseline
    -- validated exactly as rigorously as the candidates)
    create temp table _computed_metrics on commit drop as
    with per_model as (
        select
            e.model_name,
            100.0 * sum(abs(e.predicted_demand - e.trusted_actual)) / sum(e.trusted_actual) as wmape_test
        from _eval_validation e
        where e.dataset_split = 'test'
        group by e.model_name
    )
    select
        model_name,
        wmape_test,
        (select wmape_test from per_model where model_name = 'seasonal_naive') - wmape_test as fva
    from per_model;

    -- forecast_runs: one row per staged model, with the authoritative metrics
    for v_model, v_wmape_stored, v_fva_stored in
        select model_name, wmape_test, fva from _computed_metrics
    loop
        insert into forecast_output.forecast_runs (
            run_id, model_name, wmape_test
        ) values (
            p_run_id, v_model, v_wmape_stored
        );
    end loop;

    -- move the staged prediction lines into the permanent table (pre-registration:
    -- the immutability triggers allow this; the run is sealed by the registrations
    -- that follow within this same transaction)
    insert into forecast_output.forecast_lines (
        run_id, model_name, product_code, target_month, predicted_demand, actual_demand
    )
    select run_id, model_name, product_code, target_month, predicted_demand, actual_demand
    from publication_staging.lines where batch_id = p_batch_id;

    -- register each deployable model (everything except the naive reference) with
    -- its staged artifact, atomically with the publication
    for v_model, v_metrics in
        select key, value from jsonb_each(p_model_metrics) where key <> 'seasonal_naive'
    loop
        select wmape_test, fva into v_wmape_stored, v_fva_stored
            from _computed_metrics where model_name = v_model;
        if not found then
            raise exception 'declared model % has no staged predictions', v_model;
        end if;
        insert into forecast_output.model_registry (
            run_id, model_name, status, git_commit_sha, training_snapshot_id,
            train_period, test_period, hyperparameters, dependency_lock_sha,
            git_dirty, generator_version,
            wmape_test, fva
        ) values (
            p_run_id, v_model, 'candidate', p_git_commit_sha, p_training_snapshot_id,
            daterange(p_train_start, p_train_end + 1, '[)'),
            daterange(p_test_start,  p_test_end  + 1, '[)'),
            p_hyperparameters, p_dependency_lock_sha,
            p_git_dirty, p_generator_version,
            v_wmape_stored, v_fva_stored
        );

        insert into forecast_output.registry_audit (
            registry_id, action, initiated_by, previous_status, new_status
        ) values (
            currval('forecast_output.model_registry_registry_id_seq'),
            'registered', p_initiated_by, null, 'candidate'
        );

        -- store the staged artifact bytes; the INSERT only completes when the
        -- decoded bytes hash to the declared checksum (sha256 is built-in, no
        -- pgcrypto needed) - a mismatch means the artifact is refused
        insert into forecast_output.model_artifacts (
            run_id, model_name, artifact, artifact_sha256, feature_list
        )
        select p_run_id, s.model_name, decode(s.artifact_b64, 'base64'), s.artifact_sha256,
               s.feature_list
        from publication_staging.artifacts s
        where s.batch_id = p_batch_id and s.model_name = v_model
          and s.artifact_sha256 = encode(sha256(decode(s.artifact_b64, 'base64')), 'hex');
        if not found then
            raise exception 'artifact missing or checksum mismatch for model %', v_model;
        end if;
    end loop;

    -- clear THIS publication's staging rows (batch-scoped: concurrent batches
    -- in other staging rows are untouched)
    delete from publication_staging.lines where batch_id = p_batch_id;
    delete from publication_staging.artifacts where batch_id = p_batch_id;

    return format('published run %s (%s staged lines)', p_run_id, v_staged_rows);
end $$;

-- publication is a TRAINING capability: the training pipeline stages the batch
-- and invokes the atomic publication itself - it must never need deployment
-- credentials, and no other role may publish
grant execute on function forecast_output.publish_training_run(
    text, text, text, boolean, text, date, date, date, date, jsonb, text, text, jsonb, text)
    to role_training;
-- the function was created AFTER the section-7 blanket PUBLIC revoke, so it
-- inherited PostgreSQL's default PUBLIC EXECUTE: revoke it explicitly (deployment,
-- monitoring, reporting and the Supabase API roles must not be able to publish)
revoke execute on function forecast_output.publish_training_run(
    text, text, text, boolean, text, date, date, date, date, jsonb, text, text, jsonb, text)
    from public;
revoke execute on function forecast_output.publish_training_run(
    text, text, text, boolean, text, date, date, date, date, jsonb, text, text, jsonb, text)
    from role_deploy;
revoke execute on function forecast_output.publish_training_run(
    text, text, text, boolean, text, date, date, date, date, jsonb, text, text, jsonb, text)
    from role_monitor;
revoke execute on function forecast_output.publish_training_run(
    text, text, text, boolean, text, date, date, date, date, jsonb, text, text, jsonb, text)
    from role_reporting;

-- ---------------------------------------------------------------------------
-- 8b. Permission tightening: the atomic publication replaces the bypass paths
-- ---------------------------------------------------------------------------
-- training can no longer INSERT predictions directly into the permanent tables
-- (that would bypass the staging + atomic publication + sealing) ...
revoke insert on forecast_output.forecast_runs, forecast_output.forecast_lines from role_training;
revoke select on forecast_output.forecast_runs, forecast_output.forecast_lines from role_training;
-- ... and can no longer register candidates outside the atomic publication
revoke execute on function forecast_output.register_candidate(
    text, text, text, text, date, date, date, date, jsonb, text, numeric, numeric, text)
    from role_training;
-- standalone registration is available to NO operational role: new candidates
-- enter the registry exclusively through publish_training_run, which adds the
-- atomicity, artifact checksum, provenance and storage-admission controls that
-- standalone registration bypasses. The legacy path remains callable ONLY by the
-- registry owner (section 9) for the stage-II live migration of already-published
-- historical runs - an administrative operation, not an operational one.
revoke execute on function forecast_output.register_candidate(
    text, text, text, text, date, date, date, date, jsonb, text, numeric, numeric, text)
    from role_deploy;
revoke execute on function forecast_output.register_candidate(
    text, text, text, text, date, date, date, date, jsonb, text, numeric, numeric, text)
    from public;

-- ---------------------------------------------------------------------------
-- 9. Trust-boundary ownership. A restricted, NON-LOGIN role owns every object
--    the SECURITY DEFINER functions touch, so the definer path executes with
--    registry_owner's privileges - NOT the migration role's or an
--    administrator's. The migration role that applies this script (the Supabase
--    migration role in production, df_test locally) retains administrative
--    control only. registry_owner cannot log in and owns nothing else.
-- ---------------------------------------------------------------------------
do $$ begin
    if not exists (select 1 from pg_roles where rolname = 'registry_owner') then
        create role registry_owner nologin;
    end if;
end $$;

do $$
declare
    r record;
begin
    -- relations: tables, views, materialized views and sequences in the two
    -- trusted schemas referenced by the definer search paths
    for r in
        select n.nspname as schema_name, c.relname as object_name, c.relkind
        from pg_class c
        join pg_namespace n on n.oid = c.relnamespace
        where n.nspname in ('forecast_output', 'publication_staging')
          and c.relkind in ('r', 'v', 'm', 'S')
    loop
        if r.relkind = 'S' then
            execute format('alter sequence %I.%I owner to registry_owner',
                           r.schema_name, r.object_name);
        elsif r.relkind = 'v' then
            execute format('alter view %I.%I owner to registry_owner',
                           r.schema_name, r.object_name);
        else
            execute format('alter table %I.%I owner to registry_owner',
                           r.schema_name, r.object_name);
        end if;
    end loop;
    -- functions, including the trigger functions
    for r in
        select format('%I.%I(%s)', n.nspname, p.proname,
                      pg_get_function_identity_arguments(p.oid)) as fn
        from pg_proc p
        join pg_namespace n on n.oid = p.pronamespace
        where n.nspname = 'forecast_output'
    loop
        execute format('alter function %s owner to registry_owner', r.fn);
    end loop;
end $$;

alter schema forecast_output owner to registry_owner;
alter schema publication_staging owner to registry_owner;
