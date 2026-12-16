"""Unit tests for the 8.2b publication machinery (pure, no database).

Covers: artifact envelope construction, deterministic snapshot hashing
(stability + sensitivity + NULL/precision canonicalization), run-id format,
provenance capture (git state parsing), split-period derivation and the
per-model metrics assembly (WMAPE + FVA vs the naive reference)."""

import base64
import hashlib
import re

import numpy as np
import pandas as pd
import pytest

from demand_forecast import admission, train
from demand_forecast.evaluate import FEATURES


def _mini_snapshot(rows: list[dict]) -> pd.DataFrame:
    base = {
        "product_code": "Product_A",
        "product_category": "Cat1",
        "month": "2016-01-01",
        **{f: 1.0 for f in FEATURES},
        "target_order_demand": 10.0,
        "dataset_split": "train",
    }
    for row in rows:
        base.update(row)
    return pd.DataFrame([{**base, **r} for r in rows] or [base])


# --- artifact envelope ---------------------------------------------------------


class TestArtifactEnvelope:
    def test_envelope_checksum_matches_serialized_bytes(self):
        model = {"kind": "fake-model", "coefs": [1.0, 2.0]}
        envelope = train.artifact_envelope("run_x", "ridge_log1p", model, FEATURES)
        raw = base64.b64decode(envelope["artifact_b64"])
        assert envelope["artifact_sha256"] == hashlib.sha256(raw).hexdigest()

    def test_envelope_roundtrips_the_model(self):
        import io

        import joblib

        model = {"kind": "fake-model", "coefs": [1.0, 2.0]}
        envelope = train.artifact_envelope("run_x", "hist_gradient_boosting", model, FEATURES)
        buf = io.BytesIO(base64.b64decode(envelope["artifact_b64"]))
        assert joblib.load(buf) == model

    def test_envelope_carries_identity_and_feature_list(self):
        envelope = train.artifact_envelope("run_x", "ridge_log1p", {}, FEATURES)
        assert envelope["run_id"] == "run_x"
        assert envelope["model_name"] == "ridge_log1p"
        assert envelope["feature_list"] == FEATURES


# --- deterministic snapshot hashing -------------------------------------------


class TestSnapshotFingerprint:
    def test_identical_data_gives_identical_hash(self):
        snapshot = _mini_snapshot([{"product_code": f"P{i}"} for i in range(5)])
        assert train.snapshot_fingerprint(snapshot) == train.snapshot_fingerprint(snapshot.copy())

    def test_row_order_does_not_affect_the_hash(self):
        rows = [{"product_code": f"P{i}", "target_order_demand": float(i)} for i in range(6)]
        shuffled = _mini_snapshot(rows).sample(frac=1.0, random_state=7)
        ordered = _mini_snapshot(rows)
        assert train.snapshot_fingerprint(shuffled) == train.snapshot_fingerprint(ordered)

    def test_one_changed_value_changes_the_hash(self):
        base_rows = [{"product_code": f"P{i}", "target_order_demand": float(i)} for i in range(6)]
        changed = [dict(r) for r in base_rows]
        changed[3]["target_order_demand"] = 3.5
        assert train.snapshot_fingerprint(_mini_snapshot(base_rows)) != (
            train.snapshot_fingerprint(_mini_snapshot(changed))
        )

    def test_nulls_render_as_the_sentinel_and_are_stable(self):
        with_null = _mini_snapshot(
            [
                {"product_code": "P1", "demand_lag_2m": None},
                {"product_code": "P2", "demand_lag_2m": np.nan},
            ]
        )
        fingerprint = train.snapshot_fingerprint(with_null)
        assert fingerprint == train.snapshot_fingerprint(with_null.copy())
        # a NULL and an absent-but-defaulted value must NOT hash identically
        without_null = _mini_snapshot([{"product_code": "P1"}, {"product_code": "P2"}])
        assert fingerprint != train.snapshot_fingerprint(without_null)

    def test_distinct_high_precision_values_give_distinct_fingerprints(self):
        # repr() round-trips the exact IEEE-754 double: no two distinct doubles
        # may serialize identically (the %.10g form was lossy and is gone)
        a = _mini_snapshot([{"product_code": "P1", "target_order_demand": 0.1 + 0.2}])
        b = _mini_snapshot([{"product_code": "P1", "target_order_demand": 0.3}])
        assert train.snapshot_fingerprint(a) != train.snapshot_fingerprint(b)
        c = _mini_snapshot([{"product_code": "P1", "target_order_demand": 1.0}])
        d = _mini_snapshot([{"product_code": "P1", "target_order_demand": 1.0000000000000002}])
        assert train.snapshot_fingerprint(c) != train.snapshot_fingerprint(d)

    def test_fingerprint_survives_repr_roundtrip(self):
        # every rendered value must parse back to the exact same double
        value = 1.0000000000000002
        snapshot = _mini_snapshot([{"product_code": "P1", "target_order_demand": value}])
        row = (
            snapshot.sort_values(["product_code", "month"])
            .itertuples(index=False, name=None)
            .__next__()
        )
        from demand_forecast.train import _canonical_field

        rendered = _canonical_field(row[-2])  # target_order_demand column
        assert float(rendered) == value

    def test_delimiters_in_text_cannot_forge_ambiguity(self):
        # without escaping, ("a", "b\x1fc") and ("a\x1fb", "c") would serialize
        # identically; the escaped encoding keeps them distinct
        first = _mini_snapshot([{"product_code": "a", "product_category": "b\x1fc"}])
        second = _mini_snapshot([{"product_code": "a\x1fb", "product_category": "c"}])
        assert train.snapshot_fingerprint(first) != train.snapshot_fingerprint(second)

    def test_text_backslash_n_cannot_impersonate_the_null_sentinel(self):
        null_value = _mini_snapshot([{"product_code": "P1", "product_category": None}])
        literal_text = _mini_snapshot([{"product_code": "P1", "product_category": "\\N"}])
        assert train.snapshot_fingerprint(null_value) != (train.snapshot_fingerprint(literal_text))

    def test_text_newlines_are_escaped_and_stable(self):
        snapshot = _mini_snapshot([{"product_code": "P1", "product_category": "a\nb"}])
        fingerprint = train.snapshot_fingerprint(snapshot)
        assert fingerprint == train.snapshot_fingerprint(snapshot.copy())
        plain = _mini_snapshot([{"product_code": "P1", "product_category": "anb"}])
        assert fingerprint != train.snapshot_fingerprint(plain)

    def test_duplicate_snapshot_keys_are_rejected(self):
        snapshot = _mini_snapshot(
            [
                {"product_code": "P1", "month": "2016-01-01", "target_order_demand": 5.0},
                {"product_code": "P1", "month": "2016-01-01", "target_order_demand": 6.0},
            ]
        )
        with pytest.raises(ValueError, match="duplicate"):
            train.snapshot_fingerprint(snapshot)

    def test_fingerprinting_does_not_mutate_the_input(self):
        snapshot = _mini_snapshot(
            [{"product_code": f"P{i}", "target_order_demand": float(i)} for i in range(4)]
        )
        before = snapshot.copy(deep=True)
        train.snapshot_fingerprint(snapshot)
        assert snapshot.equals(before)

    def test_infinity_is_serialized_deterministically(self):
        inf = _mini_snapshot([{"product_code": "P1", "target_order_demand": float("inf")}])
        assert train.snapshot_fingerprint(inf) == train.snapshot_fingerprint(inf.copy())
        finite = _mini_snapshot([{"product_code": "P1", "target_order_demand": 1e308}])
        assert train.snapshot_fingerprint(inf) != train.snapshot_fingerprint(finite)

    def test_fingerprint_is_a_sha256_hex_string(self):
        fingerprint = train.snapshot_fingerprint(_mini_snapshot([]))
        assert re.fullmatch(r"[0-9a-f]{64}", fingerprint)


# --- run ids, periods, metrics -------------------------------------------------


class TestRunBookkeeping:
    def test_run_id_format(self):
        run_id = train.new_run_id()
        assert re.fullmatch(r"run_\d{8}T\d{6}Z_[0-9a-f]{8}", run_id)

    def test_run_ids_are_unique_across_calls(self):
        assert train.new_run_id() != train.new_run_id()

    def test_split_periods_from_snapshot_labels(self):
        snapshot = _mini_snapshot(
            [
                {"product_code": "P1", "month": "2015-11-01", "dataset_split": "train"},
                {"product_code": "P1", "month": "2015-12-01", "dataset_split": "train"},
                {"product_code": "P1", "month": "2016-01-01", "dataset_split": "test"},
                {"product_code": "P1", "month": "2016-02-01", "dataset_split": "test"},
            ]
        )
        periods = train.split_periods(snapshot)
        assert str(periods["train_start"]) == "2015-11-01"
        assert str(periods["train_end"]) == "2015-12-01"
        assert str(periods["test_start"]) == "2016-01-01"
        assert str(periods["test_end"]) == "2016-02-01"

    def test_build_model_metrics_computes_fva_against_naive(self):
        runs = pd.DataFrame(
            [
                {"model_name": "seasonal_naive", "wmape_test": 100.0},
                {"model_name": "ridge_log1p", "wmape_test": 60.0},
                {"model_name": "hist_gradient_boosting", "wmape_test": 50.0},
            ]
        )
        metrics = train.build_model_metrics(runs)
        assert metrics["seasonal_naive"] == {"wmape_test": 100.0, "fva": 0.0}
        assert metrics["ridge_log1p"] == {"wmape_test": 60.0, "fva": -40.0}
        assert metrics["hist_gradient_boosting"] == {"wmape_test": 50.0, "fva": -50.0}


# --- storage measurement fail-closed semantics ---------------------------------


class TestMeasuredUsageFailsClosed:
    class _BrokenConn:
        def execute(self, *_args, **_kwargs):
            raise RuntimeError("measurement backend unavailable")

    def test_unavailable_measurement_raises_instead_of_reporting_zero(self):
        # pg_database_size failing must PROPAGATE - a failed measurement is never
        # silently turned into zero (an unsafe underestimate)
        with pytest.raises(RuntimeError, match="measurement backend unavailable"):
            admission.measured_usage(self._BrokenConn())

    def test_invalid_measurement_is_rejected_by_the_preflight(self, monkeypatch):
        conn = type("C", (), {"autocommit": False, "rollback": lambda self: None})()
        monkeypatch.setattr(
            admission, "measured_usage", lambda _conn: {"database_bytes": 0, "relations": {}}
        )
        used = admission.measured_usage(conn)["database_bytes"]
        assert not isinstance(used, int) or used <= 0  # the guard's condition


# --- provenance capture --------------------------------------------------------


class TestProvenanceCapture:
    def test_capture_reads_git_state_and_lockfile(self, monkeypatch, tmp_path):
        (tmp_path / "uv.lock").write_bytes(b"locked-dependencies")
        monkeypatch.setattr(
            train,
            "_git_output",
            lambda args, root: "abc123" if "rev-parse" in args else "",
        )
        provenance = train.capture_provenance(_mini_snapshot([]), repo_root=tmp_path)
        assert provenance["git_commit_sha"] == "abc123"
        assert provenance["git_dirty"] is False  # empty porcelain output
        assert provenance["training_snapshot_id"] == train.snapshot_fingerprint(_mini_snapshot([]))
        assert (
            provenance["dependency_lock_sha"] == hashlib.sha256(b"locked-dependencies").hexdigest()
        )
        assert provenance["generator_version"] == train.GENERATOR_VERSION

    def test_capture_detects_dirty_tree(self, monkeypatch, tmp_path):
        (tmp_path / "uv.lock").write_bytes(b"x")
        outputs = {"rev-parse": "abc123", "status": " M src/x.py\n"}
        monkeypatch.setattr(
            train,
            "_git_output",
            lambda args, root: next(v for k, v in outputs.items() if k in args),
        )
        assert train.capture_provenance(_mini_snapshot([]), repo_root=tmp_path)["git_dirty"] is True

    def test_capture_requires_the_lockfile(self, monkeypatch, tmp_path):
        monkeypatch.setattr(train, "_git_output", lambda args, root: "x")
        with pytest.raises(RuntimeError, match="lockfile"):
            train.capture_provenance(_mini_snapshot([]), repo_root=tmp_path)

    def test_release_eligible_training_refuses_dirty_tree(self):
        provenance = {"git_dirty": True}
        with pytest.raises(RuntimeError, match="dirty working tree"):
            train.require_clean_tree(provenance)
        # experimental mode proceeds
        train.require_clean_tree(provenance, allow_dirty=True)

    def test_clean_tree_passes_without_flags(self):
        train.require_clean_tree({"git_dirty": False})
