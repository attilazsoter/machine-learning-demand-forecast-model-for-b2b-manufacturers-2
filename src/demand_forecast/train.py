"""Train the locked three-model suite (seasonal naive, Ridge log1p, HistGB) on the
dbt-materialized feature snapshot and publish results through the atomic registry.

Reads:    marts.fct_feature_snapshot_monthly   (built by `dbt build`)
Writes:   via forecast_output.publish_training_run() in ONE transaction:
          staging COPY -> forecast_runs/forecast_lines -> both candidate
          registrations -> artifacts -> audit -> staging cleanup

Publication path (8.2b): model fitting and artifact serialization complete BEFORE
the publication transaction opens; then a single transaction stages the prediction
lines, persists the artifacts and invokes the atomic publication - a crash or
connection loss before the commit leaves nothing anywhere, server-side. The
operational connection is role_training ONLY: no deployment or registry_owner
credentials are needed or accepted.

Alignment guarantee: predictions are computed for the FULL scored frame in one pass
and stored 1:1 with those rows. The DataFrame's row order (whatever order Postgres
returns the snapshot in) must never be assumed to group train and test rows into
contiguous blocks - this exact assumption once shipped 80,037 misaligned predictions
that no key-uniqueness test could catch.

Feature set (6 columns after the Phase 2 promotion of expv2_features_lags):
ref_seasonal_demand_avg, order_backlog_units, channel_inventory_units, high_season,
demand_lag_1m, demand_lag_2m.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import subprocess
import uuid
from datetime import UTC, date, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from demand_forecast import admission
from demand_forecast.evaluate import FEATURES, feature_matrix, wmape

# bumped with each pipeline-behavior change; recorded per run in model_registry
GENERATOR_VERSION = "8.2b"

_REPO_ROOT = Path(__file__).resolve().parents[2]

_SNAPSHOT_COLUMNS = [
    "product_code",
    "product_category",
    "month",
    *FEATURES,
    "target_order_demand",
    "dataset_split",
]


def load_snapshot(conn) -> pd.DataFrame:
    with conn.cursor() as cur:
        cur.execute(SNAPSHOT_QUERY)
        columns = [c.name for c in cur.description]
        rows = cur.fetchall()
    return pd.DataFrame(rows, columns=columns)


SNAPSHOT_QUERY = """
    select
        product_code, product_category, month,
        ref_seasonal_demand_avg, order_backlog_units, channel_inventory_units,
        high_season, demand_lag_1m, demand_lag_2m, target_order_demand, dataset_split
    from marts.fct_feature_snapshot_monthly
    order by product_code, month
"""


_FIELD_SEP = "\x1f"
_RECORD_SEP = "\x1e"
_NULL_SENTINEL = "\\N"
# backslash is escaped FIRST so no text value can forge a delimiter or the
# NULL sentinel - the encoding is injective for arbitrary text content
_TEXT_ESCAPES = (
    ("\\", "\\\\"),
    (_FIELD_SEP, "\\x1f"),
    (_RECORD_SEP, "\\x1e"),
    ("\n", "\\n"),
    ("\r", "\\r"),
)


def _canonical_field(value) -> str:
    """Lossless, injective canonical rendering of one snapshot value."""
    if value is None or value is pd.NaT:
        return _NULL_SENTINEL
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return _NULL_SENTINEL
        # repr() of a Python float is the shortest string that round-trips the
        # exact IEEE-754 double: lossless and deterministic across platforms
        return repr(float(value))
    if isinstance(value, (int, np.integer)):
        return repr(int(value))
    if isinstance(value, date):  # datetime.date/datetime and pd.Timestamp
        return value.isoformat()
    text = str(value)
    for raw, escaped in _TEXT_ESCAPES:
        text = text.replace(raw, escaped)
    return text


def snapshot_fingerprint(snapshot: pd.DataFrame) -> str:
    r"""Lossless deterministic SHA-256 over the snapshot's CONTENT (its identity).

    Canonical encoding: rows strictly ordered by (product_code, month); field
    delimiter \x1f; record delimiter \x1e; NULL/NaN rendered as the literal \N;
    floats via repr() (the shortest exactly-round-tripping form - distinct
    IEEE-754 doubles always serialize distinctly); text values escaped
    (backslash first, then the delimiters and newlines) so no text content can
    forge a field/record boundary or the NULL sentinel. Duplicate
    (product_code, month) keys are REJECTED: a duplicated snapshot key is
    corrupt training data, and the identity of an ambiguous frame must not be
    silently order-dependent.

    The input frame is never mutated, and callers fingerprint the SAME frame
    the training fit consumes - the fingerprint represents the data actually
    trained on, not a separately queried snapshot. The data itself lives in the
    dbt-built snapshot and is rebuildable from raw + code; nothing is backed up
    here."""
    if snapshot.duplicated(subset=["product_code", "month"]).any():
        raise ValueError(
            "snapshot has duplicate (product_code, month) keys; refusing to "
            "fingerprint ambiguous training data"
        )
    df = snapshot.sort_values(["product_code", "month"], kind="mergesort")
    records = [
        _FIELD_SEP.join(_canonical_field(value) for value in row)
        for row in df.itertuples(index=False, name=None)
    ]
    return hashlib.sha256(_RECORD_SEP.join(records).encode("utf-8")).hexdigest()


def split_periods(snapshot: pd.DataFrame) -> dict:
    """Actual train/test month bounds from the snapshot's locked split labels."""
    df = snapshot.copy()
    df["month"] = pd.to_datetime(df["month"]).dt.date
    train = sorted(df.loc[df["dataset_split"] == "train", "month"].unique())
    test = sorted(df.loc[df["dataset_split"] == "test", "month"].unique())
    if not train or not test:
        raise ValueError("snapshot must contain both 'train' and 'test' splits")
    return {
        "train_start": train[0],
        "train_end": train[-1],
        "test_start": test[0],
        "test_end": test[-1],
    }


def _git_output(args: list[str], repo_root: Path) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def capture_provenance(snapshot: pd.DataFrame, repo_root: Path | None = None) -> dict:
    """Provenance recorded for every run: exact code state, data identity,
    environment. git_commit_sha/git_dirty describe the working tree the run was
    trained on; training_snapshot_id is the deterministic snapshot fingerprint;
    dependency_lock_sha is sha256 of uv.lock (the exact locked dependency set)."""
    root = repo_root or _REPO_ROOT
    commit_sha = _git_output(["rev-parse", "HEAD"], root)
    dirty = bool(_git_output(["status", "--porcelain"], root))
    lock_path = root / "uv.lock"
    if not lock_path.exists():
        raise RuntimeError(f"dependency lockfile not found: {lock_path}")
    lock_sha = hashlib.sha256(lock_path.read_bytes()).hexdigest()
    return {
        "git_commit_sha": commit_sha,
        "git_dirty": dirty,
        "training_snapshot_id": snapshot_fingerprint(snapshot),
        "dependency_lock_sha": lock_sha,
        "generator_version": GENERATOR_VERSION,
    }


def require_clean_tree(provenance: dict, allow_dirty: bool = False) -> None:
    """Release-eligible training refuses a dirty working tree: the exact code
    state behind the artifact would not be reproducible. --allow-dirty marks the
    run EXPERIMENTAL: it publishes for research, git_dirty=true is recorded, and
    the registry's promotion gate refuses the candidate as deployment-ineligible."""
    if provenance["git_dirty"] and not allow_dirty:
        raise RuntimeError(
            "refusing release-eligible training on a dirty working tree; "
            "pass --allow-dirty to publish an experimental (deployment-ineligible) run"
        )


def artifact_envelope(run_id: str, model_name: str, model, feature_list: list[str]) -> dict:
    """Serialize a fitted model to (base64 bytes, sha256) in memory. Serialization
    completes BEFORE the publication transaction opens; the database re-computes
    the checksum from the stored bytes at registration time."""
    buf = io.BytesIO()
    joblib.dump(model, buf)
    raw = buf.getvalue()
    return {
        "run_id": run_id,
        "model_name": model_name,
        "artifact_b64": base64.b64encode(raw).decode("ascii"),
        "artifact_sha256": hashlib.sha256(raw).hexdigest(),
        "feature_list": list(feature_list),
    }


def build_model_metrics(runs: pd.DataFrame) -> dict:
    """Per-model publication metrics: test-window WMAPE and FVA (forecast value
    added) versus the seasonal-naive reference. FVA = WMAPE(model) -
    WMAPE(naive) per docs/metrics.md: NEGATIVE means the model outperforms the
    reference."""
    wmape_by_model = dict(zip(runs["model_name"], runs["wmape_test"]))
    naive = wmape_by_model["seasonal_naive"]
    return {
        name: {"wmape_test": float(w), "fva": float(w) - float(naive)}
        for name, w in wmape_by_model.items()
    }


def fit_models(snapshot: pd.DataFrame):
    """Fit the locked three-model suite. Pure: no database access.

    Returns (scored, is_train, predictions, models) where models holds the fitted
    scikit-learn objects for artifact serialization."""
    df = snapshot.copy()
    df["month"] = pd.to_datetime(df["month"])
    df["high_season"] = df["high_season"].astype(int)

    scored = (
        df[df["dataset_split"].isin(["train", "test"])]
        .sort_values(["product_code", "month"])
        .reset_index(drop=True)
    )
    is_train = (scored["dataset_split"] == "train").to_numpy()
    if not is_train.any() or is_train.all():
        raise ValueError("snapshot must contain both 'train' and 'test' splits")

    from demand_forecast.evaluate import assert_temporal_split

    assert_temporal_split(scored)  # train months must precede test months, strictly

    x_scored = feature_matrix(scored)
    y_scored = scored["target_order_demand"].to_numpy(float)
    x_train, y_train = x_scored[is_train], y_scored[is_train]
    y_train_log = np.log1p(y_train)

    # --- seasonal naive: prediction IS the reference feature in raw units ---
    pred_naive = np.maximum(scored[FEATURES[0]].to_numpy(float), 0)

    # --- ridge on log1p target ---
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    ridge.fit(x_train, y_train_log)
    pred_ridge = np.maximum(np.expm1(ridge.predict(x_scored)), 0)

    # --- gradient boosting on log1p target ---
    from sklearn.ensemble import HistGradientBoostingRegressor

    gbm = HistGradientBoostingRegressor(random_state=42)
    gbm.fit(x_train, y_train_log)
    pred_gbm = np.maximum(np.expm1(gbm.predict(x_scored)), 0)

    predictions = {
        "seasonal_naive": pred_naive,
        "ridge_log1p": pred_ridge,
        "hist_gradient_boosting": pred_gbm,
    }
    models = {"ridge_log1p": ridge, "hist_gradient_boosting": gbm}
    return scored, is_train, predictions, models


def new_run_id() -> str:
    """Second-resolution timestamp plus a random suffix: consecutive training runs
    must never collide (publish_training_run refuses duplicate run ids)."""
    return f"run_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"


def build_run_frames(
    scored: pd.DataFrame,
    is_train: np.ndarray,
    predictions: dict[str, np.ndarray],
    run_id: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assemble the (runs, lines) frames for one run id."""
    params = {
        "seasonal_naive": {"reference_feature": "ref_seasonal_demand_avg"},
        "ridge_log1p": {
            "alpha": 1.0,
            "target_transform": "log1p",
            "features_log1p": True,
            "scaler": "standard",
        },
        "hist_gradient_boosting": {
            "random_state": 42,
            "target_transform": "log1p",
            "features_log1p": True,
        },
    }

    y_scored = scored["target_order_demand"].to_numpy(float)
    runs = pd.DataFrame(
        [
            {
                "run_id": run_id,
                "model_name": name,
                "params": json.dumps(params[name]),
                "wmape_train": wmape(y_scored[is_train], pred[is_train]),
                "wmape_test": wmape(y_scored[~is_train], pred[~is_train]),
                "n_train_rows": int(is_train.sum()),
                "n_test_rows": int((~is_train).sum()),
            }
            for name, pred in predictions.items()
        ]
    )

    lines = pd.concat(
        [
            pd.DataFrame(
                {
                    "run_id": run_id,
                    "model_name": name,
                    "product_code": scored["product_code"].to_numpy(),
                    "target_month": scored["month"].dt.date.to_numpy(),
                    "predicted_demand": pred,
                    "actual_demand": y_scored,
                }
            )
            for name, pred in predictions.items()
        ],
        ignore_index=True,
    )
    return runs, lines


def run_training(snapshot: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit all locked models on the snapshot and return (runs, lines) frames."""
    scored, is_train, predictions, _models = fit_models(snapshot)
    return build_run_frames(scored, is_train, predictions, new_run_id())


def publish_training_results(
    conn,
    runs: pd.DataFrame,
    lines: pd.DataFrame,
    artifacts: list[dict],
    provenance: dict,
    periods: dict,
    initiated_by: str = "train.py",
) -> str:
    """Publish a completed training run atomically, as role_training.

    ONE transaction: COPY the prediction lines into publication_staging, insert
    the artifact envelopes, then invoke forecast_output.publish_training_run().
    The commit lands everything; any refusal or failure rolls the whole
    transaction back, and this caller purges its own staged batch afterwards (no
    stranded staging rows). On connection loss the server aborts the open
    transaction itself - nothing is committed, so no orphans exist server-side.

    A storage pre-flight (application-level guard, default configured share)
    refuses the publication BEFORE the transaction opens; the authoritative
    admission check remains the in-transaction one inside publish_training_run.
    """
    run_id = str(runs["run_id"].iloc[0])
    batch_id = f"batch_{run_id}"

    # exact staged bytes, built in memory BEFORE the transaction opens
    staged = lines.copy()
    staged.insert(0, "batch_id", batch_id)
    buf = io.StringIO()
    staged.to_csv(buf, index=False, header=False, lineterminator="\n")
    lines_payload = buf.getvalue().encode("utf-8")
    artifact_bytes_total = sum(len(base64.b64decode(a["artifact_b64"])) for a in artifacts)

    used = admission.measured_usage(conn)["database_bytes"]
    conn.rollback()  # end the read-only measurement transaction cleanly
    if not isinstance(used, int) or used <= 0:
        # fail closed: an unavailable, failed or invalid storage measurement is
        # never treated as zero - the publication is refused instead
        raise RuntimeError(
            "storage pre-flight could not obtain a trustworthy database-size "
            f"measurement (got {used!r}); refusing to publish"
        )
    decision = admission.admission_decision(
        used_bytes=used,
        cap_bytes=admission.DEFAULT_CAP_BYTES,
        projected_bytes=admission.projected_publication_bytes(
            len(lines_payload), artifact_bytes_total
        ),
    )
    if decision["status"] != "pass":
        raise RuntimeError(f"storage pre-flight refused: {decision}")

    metrics = json.dumps(build_model_metrics(runs))
    hyperparameters = json.dumps({"target_transform": "log1p", "features": FEATURES})

    try:
        with conn.cursor() as cur:
            with cur.copy(
                "copy publication_staging.lines "
                "(batch_id, run_id, model_name, product_code, target_month, "
                "predicted_demand, actual_demand) from stdin"
            ) as copy:
                copy.set_types(["text", "text", "text", "text", "date", "float8", "float8"])
                for row in staged.itertuples(index=False, name=None):
                    copy.write_row(row)
            for artifact in artifacts:
                cur.execute(
                    "insert into publication_staging.artifacts "
                    "(batch_id, run_id, model_name, artifact_b64, artifact_sha256, "
                    "feature_list) values (%s, %s, %s, %s, %s, %s::jsonb)",
                    (
                        batch_id,
                        artifact["run_id"],
                        artifact["model_name"],
                        artifact["artifact_b64"],
                        artifact["artifact_sha256"],
                        json.dumps(artifact["feature_list"]),
                    ),
                )
            cur.execute(
                "select forecast_output.publish_training_run("
                "%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s::jsonb, %s)",
                (
                    batch_id,
                    run_id,
                    provenance["git_commit_sha"],
                    provenance["git_dirty"],
                    provenance["training_snapshot_id"],
                    periods["train_start"],
                    periods["train_end"],
                    periods["test_start"],
                    periods["test_end"],
                    hyperparameters,
                    provenance["dependency_lock_sha"],
                    provenance["generator_version"],
                    metrics,
                    initiated_by,
                ),
            )
            published_run_id = cur.fetchone()[0]
        conn.commit()
        return published_run_id
    except BaseException:
        # a failed rollback means connection loss: the server aborts the open
        # transaction by itself - nothing was committed, so no orphans server-side
        conn.rollback()
        # the server rolled back; purge OUR OWN batch - no stranded staging rows
        with conn.cursor() as cur:
            cur.execute("delete from publication_staging.lines where batch_id = %s", (batch_id,))
            cur.execute(
                "delete from publication_staging.artifacts where batch_id = %s",
                (batch_id,),
            )
        conn.commit()
        raise


def write_output(conn, runs: pd.DataFrame, lines: pd.DataFrame) -> None:
    """LEGACY direct-write bootstrap helper (pre-8.2 flow simulation).

    Used ONLY by the integration-test harness to materialize an
    already-published-but-never-registered run (the legacy registry state the
    stage-II migration and the owner-only register_candidate path operate on).
    The production training flow is publish_training_results(); direct writes
    into forecast_output are revoked for every operational role."""
    import io

    with conn.cursor() as cur:
        cur.execute("create schema if not exists forecast_output")
        cur.execute(
            """
            create table if not exists forecast_output.forecast_runs (
                run_id text,
                model_name text,
                trained_at timestamptz default now(),
                params text,
                wmape_train numeric,
                wmape_test numeric,
                n_train_rows bigint,
                n_test_rows bigint
            )
            """
        )
        cur.execute(
            """
            create table if not exists forecast_output.forecast_lines (
                run_id text,
                model_name text,
                product_code text,
                target_month date,
                predicted_demand numeric,
                actual_demand numeric
            )
            """
        )
        cur.execute("truncate table forecast_output.forecast_runs")
        cur.execute("truncate table forecast_output.forecast_lines")

        for frame, table, columns in [
            (runs, "forecast_runs", list(runs.columns)),
            (lines, "forecast_lines", list(lines.columns)),
        ]:
            buffer = io.StringIO()
            frame.to_csv(buffer, index=False, header=False)
            buffer.seek(0)
            with cur.copy(
                f"copy forecast_output.{table} ({', '.join(columns)}) from stdin with (format csv)"
            ) as copy:
                copy.write(buffer.read())
    conn.commit()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train and atomically publish the locked model suite"
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="publish an EXPERIMENTAL run from a dirty working tree "
        "(deployment-ineligible; the registry refuses to promote it)",
    )
    args = parser.parse_args(argv)

    from demand_forecast import data_io

    with data_io.connect(role="role_training") as conn:
        snapshot = load_snapshot(conn)
        print(
            f"feature snapshot: {len(snapshot)} rows "
            f"(train={(snapshot['dataset_split'] == 'train').sum()}, "
            f"test={(snapshot['dataset_split'] == 'test').sum()})"
        )
        scored, is_train, predictions, models = fit_models(snapshot)
        periods = split_periods(snapshot)
        provenance = capture_provenance(snapshot)
        require_clean_tree(provenance, allow_dirty=args.allow_dirty)

        # all fitting and serialization completes BEFORE the publication transaction
        run_id = new_run_id()
        runs, lines = build_run_frames(scored, is_train, predictions, run_id)
        artifacts = [
            artifact_envelope(run_id, "ridge_log1p", models["ridge_log1p"], FEATURES),
            artifact_envelope(
                run_id, "hist_gradient_boosting", models["hist_gradient_boosting"], FEATURES
            ),
        ]
        published = publish_training_results(conn, runs, lines, artifacts, provenance, periods)

    print(runs[["model_name", "wmape_train", "wmape_test"]].round(2).to_string(index=False))
    print(
        f"published {published} "
        f"(generator {GENERATOR_VERSION}, git_dirty={provenance['git_dirty']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
