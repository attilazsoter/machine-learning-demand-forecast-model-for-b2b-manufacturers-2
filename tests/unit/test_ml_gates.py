"""Unit tests for the ML quality gate and the temporal-split guard."""

import pandas as pd
import pytest

from demand_forecast.evaluate import (
    QualityGateError,
    assert_temporal_split,
    forecast_value_added,
    quality_gate,
)


def runs_frame(rows: list[tuple[str, float | None]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["model_name", "wmape_test"])


class TestForecastValueAdded:
    def test_negative_means_model_wins(self):
        assert forecast_value_added(39.71, 41.16) == pytest.approx(-1.45)

    def test_positive_means_naive_wins(self):
        assert forecast_value_added(46.56, 41.16) > 0


class TestQualityGate:
    def test_passes_when_model_beats_naive_by_threshold(self):
        result = quality_gate(
            runs_frame([("seasonal_naive", 41.16), ("hist_gradient_boosting", 39.71)]),
            min_improvement=1.0,
        )
        assert result["status"] == "pass"
        assert result["best_model"] == "hist_gradient_boosting"
        assert result["fva"] == pytest.approx(-1.45)

    def test_fails_when_improvement_below_threshold(self):
        with pytest.raises(QualityGateError, match="quality gate failed"):
            quality_gate(
                runs_frame([("seasonal_naive", 41.16), ("hist_gradient_boosting", 40.5)]),
                min_improvement=1.0,
            )

    def test_zero_threshold_still_fails_when_model_loses(self):
        # advisory mode (threshold 0) still blocks a model that LOSES to naive
        with pytest.raises(QualityGateError, match="FVA \\+1\\.00"):
            quality_gate(
                runs_frame([("seasonal_naive", 40.0), ("hist_gradient_boosting", 41.0)]),
                min_improvement=0.0,
            )

    def test_best_model_selected_among_multiple(self):
        result = quality_gate(
            runs_frame(
                [
                    ("seasonal_naive", 41.16),
                    ("ridge_log1p", 45.89),
                    ("hist_gradient_boosting", 39.71),
                ]
            ),
            min_improvement=1.0,
        )
        assert result["best_model"] == "hist_gradient_boosting"

    def test_nan_metrics_are_ignored(self):
        result = quality_gate(
            runs_frame(
                [
                    ("seasonal_naive", 41.16),
                    ("broken_model", float("nan")),
                    ("hist_gradient_boosting", 39.71),
                ]
            ),
            min_improvement=1.0,
        )
        assert result["status"] == "pass"

    def test_skips_when_only_naive_exists(self):
        result = quality_gate(runs_frame([("seasonal_naive", 41.16)]), min_improvement=1.0)
        assert result["status"] == "skipped"

    def test_skips_when_empty(self):
        assert quality_gate(runs_frame([]), min_improvement=1.0)["status"] == "skipped"


class TestTemporalSplitGuard:
    def test_valid_split_passes(self):
        scored = pd.DataFrame(
            {
                "dataset_split": ["train", "train", "test"],
                "month": pd.to_datetime(["2015-11-01", "2015-12-01", "2016-01-01"]),
            }
        )
        assert_temporal_split(scored)  # no raise

    def test_interleaved_split_raises(self):
        # test month BEFORE a train month: training on the future relative to eval
        scored = pd.DataFrame(
            {
                "dataset_split": ["train", "test", "train"],
                "month": pd.to_datetime(["2015-11-01", "2015-12-01", "2016-01-01"]),
            }
        )
        with pytest.raises(ValueError, match="temporal split violation"):
            assert_temporal_split(scored)

    def test_missing_split_raises(self):
        scored = pd.DataFrame(
            {
                "dataset_split": ["train", "train"],
                "month": pd.to_datetime(["2015-11-01", "2015-12-01"]),
            }
        )
        with pytest.raises(ValueError, match="both 'train' and 'test'"):
            assert_temporal_split(scored)
