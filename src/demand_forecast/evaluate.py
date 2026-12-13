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
