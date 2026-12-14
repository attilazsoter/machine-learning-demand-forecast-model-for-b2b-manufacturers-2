"""Regression tests for the training core - most importantly the ROW-ALIGNMENT bug
that once shipped 80,037 misattached predictions: the snapshot arrives in an
interleaved physical order (test rows between train rows) and the stored predictions
must still pair 1:1 with their own product-month."""

import pandas as pd
import pytest

from demand_forecast.evaluate import wmape
from demand_forecast.train import run_training


def interleaved_snapshot() -> pd.DataFrame:
    """Two products, four months, PHYSICALLY INTERLEAVED (test rows first and last in
    row order) while staying temporally valid (all train months < all test months).
    The old implementation attached concat(train_preds, test_preds) to this interleaved
    order and mispaired every row. Every row has a DISTINCT ref value so any
    mispairing changes the stored prediction."""
    rows = []
    for month, split, ref_a, ref_b in [
        ("2016-01-01", "test", 100.0, 250.0),  # test row FIRST in physical order
        ("2015-11-01", "train", 110.0, 260.0),
        ("2015-12-01", "train", 120.0, 270.0),
        ("2016-02-01", "test", 130.0, 280.0),  # test row LAST
    ]:
        for product, ref in [("Product_A", ref_a), ("Product_B", ref_b)]:
            rows.append(
                {
                    "product_code": product,
                    "product_category": "Category_001",
                    "month": pd.Timestamp(month),
                    "ref_seasonal_demand_avg": ref,
                    "order_backlog_units": 10.0,
                    "channel_inventory_units": 20.0,
                    "high_season": 0,
                    "demand_lag_1m": 5.0,
                    "demand_lag_2m": 7.0,
                    "target_order_demand": ref * 2.0,
                    "dataset_split": split,
                }
            )
    return pd.DataFrame(rows)


class TestRunTrainingAlignment:
    def test_naive_predictions_equal_ref_feature_for_their_own_row(self):
        _runs, lines = run_training(interleaved_snapshot())
        naive = lines[lines["model_name"] == "seasonal_naive"]
        snapshot = interleaved_snapshot().set_index(["product_code", "month"])
        for _, row in naive.iterrows():
            expected = snapshot.loc[
                (row["product_code"], pd.Timestamp(row["target_month"])),
                "ref_seasonal_demand_avg",
            ]
            assert row["predicted_demand"] == expected

    def test_reported_wmape_reproducible_from_stored_lines(self):
        # THE invariant the misalignment bug broke: the metrics published in
        # forecast_runs must be recomputable from the stored forecast_lines.
        runs, lines = run_training(interleaved_snapshot())
        snapshot = interleaved_snapshot()
        test_keys = set(
            zip(
                snapshot.loc[snapshot["dataset_split"] == "test", "product_code"],
                snapshot.loc[snapshot["dataset_split"] == "test", "month"],
            )
        )
        reported = runs.set_index("model_name")["wmape_test"]
        for model, reported_value in reported.items():
            stored = lines[lines["model_name"] == model]
            in_test = [
                (product, pd.Timestamp(month)) in test_keys
                for product, month in zip(stored["product_code"], stored["target_month"])
            ]
            test_rows = stored[pd.Series(in_test, index=stored.index)]
            recomputed = wmape(
                test_rows["actual_demand"].to_numpy(float),
                test_rows["predicted_demand"].to_numpy(float),
            )
            assert recomputed == pytest.approx(reported_value, abs=0.01)

    def test_lines_cover_every_scored_row_once_per_model(self):
        runs, lines = run_training(interleaved_snapshot())
        assert len(lines) == 3 * 8  # 3 models x (2 products x 4 months)
        assert (lines.groupby("model_name").size() == 8).all()
        assert runs["n_train_rows"].eq(4).all() and runs["n_test_rows"].eq(4).all()

    def test_actual_demand_is_never_permuted(self):
        # stored actual must equal the snapshot target for the same key
        _, lines = run_training(interleaved_snapshot())
        snapshot = interleaved_snapshot().set_index(["product_code", "month"])
        for _, row in lines.iterrows():
            expected = snapshot.loc[
                (row["product_code"], pd.Timestamp(row["target_month"])),
                "target_order_demand",
            ]
            assert row["actual_demand"] == expected
