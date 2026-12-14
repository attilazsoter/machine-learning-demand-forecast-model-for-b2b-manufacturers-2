"""Train the locked three-model suite (seasonal naive, Ridge log1p, HistGB) on the
dbt-materialized feature snapshot and publish predictions to forecast_output.

Reads:    marts.fct_feature_snapshot_monthly   (built by `dbt build`)
Writes:   forecast_output.forecast_runs        (one row per model: params + metrics)
          forecast_output.forecast_lines       (per product x target-month predictions)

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

import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from demand_forecast.evaluate import FEATURES, feature_matrix, wmape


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


def run_training(snapshot: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit all locked models on the snapshot and return (runs, lines) frames."""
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

    run_id = f"run_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"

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


def write_output(conn, runs: pd.DataFrame, lines: pd.DataFrame) -> None:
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


def main() -> int:
    from demand_forecast import data_io

    with data_io.connect() as conn:
        snapshot = load_snapshot(conn)
        print(
            f"feature snapshot: {len(snapshot)} rows "
            f"(train={(snapshot['dataset_split'] == 'train').sum()}, "
            f"test={(snapshot['dataset_split'] == 'test').sum()})"
        )
        runs, lines = run_training(snapshot)
        write_output(conn, runs, lines)

    print(runs[["model_name", "wmape_train", "wmape_test"]].round(2).to_string(index=False))
    print(f"forecast_output: {len(runs)} run rows, {len(lines)} prediction lines")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
