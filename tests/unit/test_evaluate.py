"""Unit tests for the shared metric + feature-transform helpers."""

import numpy as np
import pandas as pd
import pytest

from demand_forecast.evaluate import feature_matrix, wmape


class TestWmape:
    def test_perfect_prediction_is_zero(self):
        assert wmape(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])) == 0.0

    def test_known_value(self):
        # sum|err| = |1-2| + |3-2| = 2 ; sum|y| = 6 -> 33.33%
        assert wmape(np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 2.0])) == pytest.approx(
            33.333, abs=0.01
        )

    def test_tolerates_zero_actuals(self):
        # MAPE would divide by zero here; WMAPE weights by volume instead:
        # sum|err| = 5+5+5 = 15, sum|y| = 10 -> 150%
        assert wmape(np.array([0.0, 0.0, 10.0]), np.array([5.0, 5.0, 5.0])) == pytest.approx(150.0)

    def test_all_zero_actuals_returns_nan(self):
        assert np.isnan(wmape(np.array([0.0, 0.0]), np.array([1.0, 1.0])))

    def test_ignores_prediction_sign_symmetry(self):
        # over- and under-prediction count equally
        up = wmape(np.array([10.0]), np.array([20.0]))
        down = wmape(np.array([10.0]), np.array([0.0]))
        assert up == down == 100.0


class TestFeatureMatrix:
    def test_numeric_columns_are_log1p_transformed(self):
        frame = pd.DataFrame({"demand": [0.0, 100.0]})
        out = feature_matrix(frame, ["demand"])
        assert out[:, 0] == pytest.approx(np.log1p([0.0, 100.0]))

    def test_binary_columns_pass_through(self):
        frame = pd.DataFrame({"flag": [0.0, 1.0, 0.0]})
        out = feature_matrix(frame, ["flag"])
        assert (out[:, 0] == np.array([0.0, 1.0, 0.0])).all()

    def test_negative_values_are_clipped_before_transform(self):
        frame = pd.DataFrame({"demand": [-5.0, 100.0]})
        out = feature_matrix(frame, ["demand"])
        assert out[:, 0][0] == 0.0  # log1p(clip(-5, 0)) == 0

    def test_column_order_follows_requested_list(self):
        frame = pd.DataFrame({"b": [10.0], "a": [10.0], "flag": [1.0]})
        out = feature_matrix(frame, ["a", "flag", "b"])
        assert out[0, 0] == np.log1p(10.0)
        assert out[0, 1] == 1.0
        assert out[0, 2] == np.log1p(10.0)

    def test_default_columns_are_the_six_promoted_features(self):
        from demand_forecast.evaluate import FEATURES

        assert len(FEATURES) == 6
        assert "demand_lag_1m" in FEATURES and "demand_lag_2m" in FEATURES
