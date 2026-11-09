"""Train the locked three-model suite (seasonal naive, Ridge log1p, HistGB) on ONE
experiment feature table from the `experiments` schema, and print a JSON results
block. This is the shared trainer for the Phase 2 variant tournament - it never
touches `forecast_output` (the canonical handoff for the deployed model).

Usage:
    python training/run_variant.py \
        --variant expv2_lags \
        --relation experiments.expv2_features_lags \
        --features demand_lag_1m,demand_lag_2m \
        [--category-column product_category]

Relation contract (column names fixed):
    product_code, month, target_order_demand, dataset_split,
    ref_seasonal_demand_avg, <feature columns...> [, product_category]

Rules (identical to training/train.py so results are strictly comparable):
- split: dataset_split in ('train','test') only; test = 2016-01..2016-06
- seasonal naive: prediction = ref_seasonal_demand_avg (raw units, clipped at 0)
- Ridge: StandardScaler + Ridge(alpha=1.0) on log1p target
- HistGB: HistGradientBoostingRegressor(random_state=42) on log1p target
- features: binary 0/1 columns pass through; other numeric columns get log1p
- deterministic: random_state=42
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import supadb  # noqa: E402


def wmape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.sum(np.abs(y_true))
    if denom == 0:
        return float("nan")
    return 100.0 * float(np.sum(np.abs(y_true - y_pred)) / denom)


def feature_matrix(frame: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    cols = []
    for col in feature_cols:
        values = frame[col].to_numpy(float)
        if np.isin(values, (0.0, 1.0)).all():
            cols.append(values)  # binary: passthrough
        else:
            cols.append(np.log1p(np.clip(values, 0, None)))
    return np.column_stack(cols)


def load_relation(relation: str) -> pd.DataFrame:
    import psycopg
    from psycopg import sql

    parts = relation.split(".")
    if len(parts) != 2 or not all(p.replace("_", "").isalnum() for p in parts):
        raise SystemExit(f"--relation must be schema.table, got: {relation!r}")
    query = sql.SQL("select * from {}.{}").format(
        sql.Identifier(parts[0]), sql.Identifier(parts[1])
    )
    with supadb.connect() as conn:
        with conn.cursor() as cur:
            cur.execute(query)
            columns = [c.name for c in cur.description]
            rows = cur.fetchall()
    return pd.DataFrame(rows, columns=columns)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--relation", required=True)
    parser.add_argument("--features", required=True, help="comma-separated feature columns")
    parser.add_argument("--category-column", default="product_category")
    args = parser.parse_args()

    df = load_relation(args.relation)
    df["month"] = pd.to_datetime(df["month"])

    required = {
        "product_code", "month", "target_order_demand", "dataset_split",
        "ref_seasonal_demand_avg",
    } | set(args.features.split(","))
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"relation {args.relation} is missing columns: {sorted(missing)}")

    train = df[df["dataset_split"] == "train"]
    test = df[df["dataset_split"] == "test"]
    if train.empty or test.empty:
        raise SystemExit("relation must contain both train and test rows")

    x_train = feature_matrix(train, args.features.split(","))
    x_test = feature_matrix(test, args.features.split(","))
    y_train = train["target_order_demand"].to_numpy(float)
    y_test = test["target_order_demand"].to_numpy(float)
    y_train_log = np.log1p(y_train)

    pred_naive_tr = np.maximum(train["ref_seasonal_demand_avg"].to_numpy(float), 0)
    pred_naive_te = np.maximum(test["ref_seasonal_demand_avg"].to_numpy(float), 0)

    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    ridge.fit(x_train, y_train_log)
    pred_ridge_te = np.maximum(np.expm1(ridge.predict(x_test)), 0)
    pred_ridge_tr = np.maximum(np.expm1(ridge.predict(x_train)), 0)

    gbm = HistGradientBoostingRegressor(random_state=42)
    gbm.fit(x_train, y_train_log)
    pred_gbm_te = np.maximum(np.expm1(gbm.predict(x_test)), 0)
    pred_gbm_tr = np.maximum(np.expm1(gbm.predict(x_train)), 0)

    predictions = {
        "seasonal_naive": (pred_naive_tr, pred_naive_te),
        "ridge_log1p": (pred_ridge_tr, pred_ridge_te),
        "hist_gradient_boosting": (pred_gbm_tr, pred_gbm_te),
    }

    models = [
        {
            "model_name": name,
            "wmape_train": round(wmape(y_train, tr), 2),
            "wmape_test": round(wmape(y_test, te), 2),
        }
        for name, (tr, te) in predictions.items()
    ]

    per_category = None
    if args.category_column in test.columns:
        best = min(
            (m for m in models if m["model_name"] != "seasonal_naive"),
            key=lambda m: m["wmape_test"],
        )
        per_cat_rows = {}
        for name in ["seasonal_naive", best["model_name"]]:
            preds = predictions[name][1]
            frame = pd.DataFrame(
                {
                    "cat": test[args.category_column].to_numpy(),
                    "y": y_test,
                    "p": preds,
                }
            )
            grouped = frame.groupby("cat").apply(
                lambda g: wmape(g["y"].to_numpy(), g["p"].to_numpy()),
                include_groups=False,
            )
            per_cat_rows[name] = {k: round(v, 2) for k, v in grouped.items()}
        per_category = {
            "best_non_naive_model": best["model_name"],
            "wmape_test_by_category": per_cat_rows,
        }

    result = {
        "variant": args.variant,
        "relation": args.relation,
        "n_features": len(args.features.split(",")),
        "n_train_rows": len(train),
        "n_test_rows": len(test),
        "models": models,
        "per_category": per_category,
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
