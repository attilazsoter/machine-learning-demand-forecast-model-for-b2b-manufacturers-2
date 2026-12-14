"""Shared metric + feature-transform helpers used by training and the test suite.

Kept separate from the training module so the quality-gate tests can import the
exact same functions the deployed pipeline runs - no duplicated logic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "ref_seasonal_demand_avg",
    "order_backlog_units",
    "channel_inventory_units",
    "high_season",
    "demand_lag_1m",
    "demand_lag_2m",
]


def wmape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted MAPE in percent - the demand-forecast standard that tolerates zeros.

    MAPE is undefined when actual = 0, and monthly product demand is full of zero
    months; WMAPE weights every series element by its volume instead.
    """
    denom = np.sum(np.abs(y_true))
    if denom == 0:
        return float("nan")
    return 100.0 * float(np.sum(np.abs(y_true - y_pred)) / denom)


def feature_matrix(frame: pd.DataFrame, feature_cols: list[str] | None = None) -> np.ndarray:
    """Modeling features: log1p on heavy-tailed numeric columns (linear models in log
    space become multiplicative; extreme z-scores no longer extrapolate absurdly);
    binary 0/1 columns pass through. Same rule everywhere - training, tournament
    trainer, and tests."""
    cols = feature_cols or FEATURES
    out = []
    for col in cols:
        values = frame[col].to_numpy(float)
        if np.isin(values, (0.0, 1.0)).all():
            out.append(values)
        else:
            out.append(np.log1p(np.clip(values, 0, None)))
    return np.column_stack(out)


def forecast_value_added(model_wmape: float, naive_wmape: float) -> float:
    """FVA: improvement over the seasonal-naive reference. NEGATIVE = the model beats
    the naive rule (adds value); positive = the naive rule is better."""
    return model_wmape - naive_wmape


class QualityGateError(AssertionError):
    """Raised when the best non-naive model fails the improvement threshold."""


def quality_gate(
    runs: pd.DataFrame,
    min_improvement: float = 1.0,
) -> dict:
    """Model quality gate: the best non-naive model must beat seasonal naive by at
    least `min_improvement` WMAPE points, otherwise deployment is blocked.

    `runs` needs columns model_name and wmape_test. Rows with NaN metrics (undefined
    WMAPE) are ignored. Returns a structured result; raises QualityGateError on fail.
    """
    scored = runs[["model_name", "wmape_test"]].dropna()
    naive = scored.loc[scored["model_name"] == "seasonal_naive", "wmape_test"]
    others = scored.loc[scored["model_name"] != "seasonal_naive", "wmape_test"]
    if naive.empty or others.empty:
        return {"status": "skipped", "reason": "no naive or no non-naive model runs"}
    naive_wmape = float(naive.iloc[0])
    best = others.idxmin()
    best_model, best_wmape = scored.loc[best, "model_name"], float(others.min())
    fva = forecast_value_added(best_wmape, naive_wmape)
    result = {
        "status": "pass" if fva <= -min_improvement else "fail",
        "naive_wmape": naive_wmape,
        "best_model": best_model,
        "best_wmape": best_wmape,
        "fva": fva,
        "min_improvement": min_improvement,
    }
    if result["status"] == "fail":
        raise QualityGateError(
            f"quality gate failed: best model {best_model!r} WMAPE {best_wmape:.2f}% "
            f"vs naive {naive_wmape:.2f}% (FVA {fva:+.2f} pts, "
            f"required improvement >= {min_improvement:.2f} pts)"
        )
    return result


def assert_temporal_split(scored: pd.DataFrame) -> None:
    """Guard: the locked split must be strictly temporal - every train month strictly
    earlier than every test month. Guards against split regressions that would train
    on the future relative to the evaluation window."""
    months_train = scored.loc[scored["dataset_split"] == "train", "month"]
    months_test = scored.loc[scored["dataset_split"] == "test", "month"]
    if months_train.empty or months_test.empty:
        raise ValueError("snapshot must contain both 'train' and 'test' splits")
    if months_train.max() >= months_test.min():
        raise ValueError(
            f"temporal split violation: latest train month {months_train.max()} "
            f"is not earlier than earliest test month {months_test.min()}"
        )
