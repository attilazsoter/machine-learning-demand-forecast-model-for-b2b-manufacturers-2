# Model Lifecycle

How a demand-forecast model moves from training data to production serving in
this repository, and how it is monitored, retrained and rolled back.

## The lifecycle at a glance

```mermaid
flowchart TB
    S["feature snapshot<br/>(dbt-built, point-in-time)"] --> T["train.py<br/>fit 3 models · serialize artifacts<br/>capture provenance"]
    T --> P["publish_training_run()<br/>ONE transaction: staging COPY,<br/>runs/lines, candidate registrations,<br/>sha256-verified artifacts, audit,<br/>staging cleanup"]
    P --> C["candidate<br/>(deployment-ineligible until promoted)"]
    C -->|"promote_candidate()<br/>naive gate · champion-challenger<br/>population equality · dirty-tree<br/>ineligibility · audit"| A["ACTIVE<br/>(authoritative production)"]
    C -->|"reject_candidate()"| X["rejected"]
    A -->|"rollback_model()<br/>horizon precheck · audit"| R["previously approved model<br/>re-activated"]
    A --> V["coordinated rebuild<br/>dbt build --select int_active_model_run+ rpt_registry_state"]
    R --> V
    V --> M["rpt_model_monitoring<br/>historical evaluation performance,<br/>simulated degradation signal"]
    M -->|"degradation hint<br/>(human evaluation)"| T
```

## Stages

### 1. Train (`train.py`, role_training)

`train.py` fits the locked three-model suite (seasonal naive, Ridge log1p,
HistGB) on the dbt-built feature snapshot, serializes the deployable models to
sha256-checksummed artifacts, captures provenance (Git commit, dirty-tree flag,
deterministic snapshot fingerprint, `uv.lock` hash, generator version, actual
train/test months) and invokes the atomic publication. The training identity
needs only staging access and EXECUTE on the publication function — no
deployment credentials.

### 2. Publish (`publish_training_run`, one transaction)

The publication independently validates everything before anything permanent is
written: evaluation windows against the trusted snapshot's splits, exact
per-model evaluation populations, staged actuals against the trusted snapshot,
WMAPE recomputation against the trusted actuals within a documented 0.01
tolerance, FVA consistency, and degenerate-population refusal. The database
stores its **own computed** metrics, not the caller's claims. Any failure rolls
the entire publication back and purges the staged batch.

### 3. Candidate (governance state)

Published models enter the registry as **candidates**: visible in the
registry-state reporting, never in production serving. Every registered
prediction is immutable from this point.

### 4. Promote or reject (role_deploy, human decision)

`promote_candidate` enforces, in order: candidate status, dirty-tree
deployment ineligibility, the naive-baseline improvement gate, the
champion-challenger key-level population comparison, and evaluation-population
equality with the incumbent. Promotion retires the incumbent and activates the
challenger in one transaction, with audit records. `reject_candidate` records a
terminal rejection.

### 5. Serve (coordinated rebuild)

Registry activation becomes database-reporting visibility at the next
coordinated rebuild, and Power BI visibility at the next dataset refresh after
that. `fct_production_forecast_monthly` serves exactly the active model;
`fct_forecast_monthly` / `fct_forecast_accuracy_monthly` serve the active run's
comparative analytics (naive baseline, FVA context, unpromoted siblings).

### 6. Monitor (`rpt_model_monitoring`)

**Honest scope:** the dataset's history ends at the forecast horizon, so no new
realized actuals arrive after publication. The monitoring surface reports the
served model's **historical evaluation-window performance** (its stored
predictions against recorded demand) and a **simulated degradation signal**.

- **Metric:** cumulative served WMAPE (percent, volume-weighted, over the
  model's stored evaluation months).
- **Degradation threshold:** cumulative served WMAPE > training WMAPE × 1.25.
- **Evaluation window:** the model's locked test period, as stored in the
  registry.
- **Missing-data behavior:** months without accuracy rows are absent from the
  surface; the flag is NULL while the cumulative denominator is zero.
- **Limitation:** this is not live post-publication production monitoring —
  there is no post-horizon data stream to compare against. The degradation
  flag is a retraining **hint for human evaluation**, never an automated
  trigger.

### 7. Retrain (the loop closes)

Retraining is the same procedure re-entered: a newly trained candidate is
published, evaluated by the same gates against the incumbent, and promoted or
rejected by explicit human decision. The repository's integration test
`test_promote_switch_and_revert_within_one_run` exercises the full cycle —
publication, promotion, same-run model switching, rollback and serving-state
verification — as automated evidence of the controlled lifecycle.

**What the automated evidence demonstrates — and what it does not:** the
integration scenario proves the *controlled retraining mechanics* end to end
(a challenger published, gate-evaluated, promoted, served, and revertible) plus
the monitoring surface's historical performance reporting. It does **not**
demonstrate an organically fired degradation signal followed by a retrain:
this repository's dataset is static, so a served model's evaluation-window
performance is fixed by its stored predictions and the simulated degradation
flag cannot fire organically (its threshold logic is verified directly at the
boundary instead). In a live deployment with a post-horizon actuals stream,
the same monitoring surface would compare *realized* performance against the
training baseline and the flag would become a genuine retraining trigger —
still resolved by the explicitly initiated, human-approved procedure
documented here, never by automation.

## Recovery procedures

- **Publication failed:** nothing was written (atomic). Fix the staging batch
  and re-publish.
- **Promotion succeeded, rebuild failed:** the registry is authoritative;
  reporting keeps its previous (possibly partially refreshed) state. Re-run
  `dbt build --select int_active_model_run+ rpt_registry_state` — idempotent.
- **Bad model promoted:** `rollback_model` re-activates the previously approved
  model (subject to the horizon precheck); the next rebuild restores serving.

## Stage II carry-forward

- Historical candidates registered through the owner-only `register_candidate`
  path carry unvalidated metrics: they must either be re-validated with the
  trusted recomputation or remain deployment-ineligible (the `legacy` flag
  marks them).
- Training-snapshot identity: the publication validates
  evaluation-population/actual-demand consistency against the snapshot; full
  feature-snapshot provenance verification (the snapshot fingerprint against a
  rebuilt snapshot) is a Stage II concern.
- Migration readiness: the foundation script is provision-once (not
  idempotent); Stage II needs migration version tracking, initialized-
  environment detection, transaction boundaries and partial-failure recovery.
