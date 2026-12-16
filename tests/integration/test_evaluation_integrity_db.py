"""Step 8.3 remediation tests: trusted evaluation-metric validation.

The publication function independently verifies the declared evaluation metrics
against the staged prediction lines and the TRUSTED feature snapshot, stores
the authoritative database-computed values, and refuses - atomically, before
any permanent write - every manipulation scenario tested here:

- declared candidate / naive WMAPE diverging from the trusted recomputation;
- manipulated staged actual_demand (the trusted snapshot is the source of truth);
- evaluation populations that differ in keys at equal row counts, missing,
  unexpected or duplicate keys;
- evaluation windows inconsistent with the trusted snapshot's splits;
- inconsistent declared FVA; invalid (NULL / non-finite / negative) metrics;
- degenerate (zero-denominator) evaluation populations;
- tolerance boundaries and authoritative (computed, not declared) storage."""

import base64
import hashlib
import io
import json
import uuid
from datetime import timedelta

import joblib
import numpy as np
import pandas as pd
import psycopg
import pytest

from demand_forecast import train

pytestmark = pytest.mark.usefixtures("serving_warehouse")

PROTECTED_RELATIONS = (
    "forecast_output.forecast_runs",
    "forecast_output.forecast_lines",
    "forecast_output.model_registry",
    "forecast_output.model_artifacts",
)


def _connect_role(serving, role):
    info = dict(serving["conninfo"])
    info["user"] = role
    info["password"] = serving["role_passwords"][role]
    conn = psycopg.connect(**info)
    conn.autocommit = True
    return conn


def _admin(serving):
    conn = psycopg.connect(**serving["conninfo"])
    conn.autocommit = True
    return conn


def _permanent_counts(serving, run_id):
    admin = _admin(serving)
    counts = {
        table: admin.execute(
            f"select count(*) from forecast_output.{table} where run_id = %s",
            (run_id,),
        ).fetchone()[0]
        for table in ("forecast_runs", "forecast_lines", "model_registry", "model_artifacts")
    }
    admin.close()
    return counts


def _assert_refused_atomically(serving, run_id, batch_id):
    """Atomic refusal: no partial permanent publication, no orphaned staging."""
    assert _permanent_counts(serving, run_id) == {
        "forecast_runs": 0,
        "forecast_lines": 0,
        "model_registry": 0,
        "model_artifacts": 0,
    }
    admin = _admin(serving)
    assert (
        admin.execute(
            "select count(*) from publication_staging.lines where batch_id = %s",
            (batch_id,),
        ).fetchone()[0]
        == 0
    )
    assert (
        admin.execute(
            "select count(*) from publication_staging.artifacts where batch_id = %s",
            (batch_id,),
        ).fetchone()[0]
        == 0
    )
    admin.close()


def _recomputed_wmape(scored, is_train, predictions):
    """The test-window WMAPE per model, recomputed exactly as the database does:
    100 x sum(abs(predicted - trusted_actual)) / sum(trusted_actual)."""
    y = scored["target_order_demand"].to_numpy(float)[~is_train]
    months = scored.loc[~is_train, "month"].astype(str)
    in_window = ((months >= "2016-01-01") & (months <= "2016-06-01")).to_numpy()
    result = {}
    for name, pred in predictions.items():
        p = pred[~is_train][in_window]
        a = y[in_window]
        result[name] = 100.0 * float(np.abs(p - a).sum()) / float(a.sum())
    return result


class _RefusingPublication:
    """Builds a publication with deliberately wrong declarations / staged rows
    and remembers its identities for the nothing-written assertions."""

    def __init__(
        self,
        serving,
        declared_overrides=None,
        tamper=None,
        metrics_json=None,
        shift_test_end_days=0,
    ):
        self.serving = serving
        self.declared_overrides = declared_overrides
        self.tamper = tamper
        self.metrics_json = metrics_json
        self.shift_test_end_days = shift_test_end_days
        self.run_id = f"run_refuse_{uuid.uuid4().hex[:8]}"
        self.batch_id = f"batch_{self.run_id}"

    def publish(self):
        conn = _connect_role(self.serving, "role_training")
        snapshot = train.load_snapshot(conn)
        scored, is_train, predictions, models = train.fit_models(snapshot)
        periods = train.split_periods(snapshot)
        if self.shift_test_end_days:
            periods = dict(periods)
            periods["test_end"] = periods["test_end"] + timedelta(days=self.shift_test_end_days)
        provenance = self.serving["clean_provenance"]
        train.require_clean_tree(provenance, allow_dirty=False)
        runs, lines = train.build_run_frames(scored, is_train, predictions, self.run_id)
        if self.declared_overrides is not None:
            computed = _recomputed_wmape(scored, is_train, predictions)
            declared = {**computed, **self.declared_overrides}
            runs.loc[:, "wmape_test"] = runs["model_name"].map(declared).fillna(runs["wmape_test"])
        if self.tamper is not None:
            lines = self.tamper(lines.copy())
        artifacts = [
            train.artifact_envelope(
                self.run_id, "ridge_log1p", models["ridge_log1p"], train.FEATURES
            ),
            train.artifact_envelope(
                self.run_id,
                "hist_gradient_boosting",
                models["hist_gradient_boosting"],
                train.FEATURES,
            ),
        ]
        if self.metrics_json is not None:
            self._raw_publish(conn, runs, lines, artifacts, periods)
        else:
            train.publish_training_results(
                conn, runs, lines, artifacts, provenance, periods, initiated_by="it-integrity"
            )

    def _raw_publish(self, conn, runs, lines, artifacts, periods):
        """Stage everything, then invoke publish_training_run with a hand-built
        metrics payload (the declared-metrics interface, exercised directly).
        The staging runs in the SAME transaction as the publication; any failure
        rolls both back and purges the batch - no orphaned staging rows."""
        batch_id = self.batch_id
        conn.autocommit = False
        try:
            self._stage_and_invoke(conn, runs, lines, artifacts, periods)
            conn.commit()
        except BaseException:
            conn.rollback()
            with conn.cursor() as cur:
                cur.execute(
                    "delete from publication_staging.lines where batch_id = %s", (batch_id,)
                )
                cur.execute(
                    "delete from publication_staging.artifacts where batch_id = %s", (batch_id,)
                )
            conn.commit()
            raise
        finally:
            conn.autocommit = True

    def _stage_and_invoke(self, conn, runs, lines, artifacts, periods):
        batch_id = self.batch_id
        with conn.cursor() as cur:
            with cur.copy(
                "copy publication_staging.lines "
                "(batch_id, run_id, model_name, product_code, target_month, "
                "predicted_demand, actual_demand) from stdin"
            ) as copy:
                copy.set_types(["text", "text", "text", "text", "date", "float8", "float8"])
                for row in lines.itertuples(index=False):
                    copy.write_row(
                        (
                            batch_id,
                            self.run_id,
                            row.model_name,
                            row.product_code,
                            row.target_month,
                            row.predicted_demand,
                            row.actual_demand,
                        )
                    )
            for artifact in artifacts:
                cur.execute(
                    "insert into publication_staging.artifacts "
                    "(batch_id, run_id, model_name, artifact_b64, artifact_sha256, feature_list) "
                    "values (%s, %s, %s, %s, %s, %s::jsonb)",
                    (
                        batch_id,
                        self.run_id,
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
                    self.run_id,
                    "0" * 64,
                    False,
                    "integrity-snapshot",
                    periods["train_start"],
                    periods["train_end"],
                    periods["test_start"],
                    periods["test_end"],
                    "{}",
                    "0" * 64,
                    train.GENERATOR_VERSION,
                    self.metrics_json,
                    "it-integrity",
                ),
            )


class TestDeclaredMetricRefusals:
    def test_incorrect_declared_candidate_wmape_refused(self, serving_warehouse):
        serving = serving_warehouse
        refusing = _RefusingPublication(serving, declared_overrides={"hist_gradient_boosting": 1.0})
        with pytest.raises(
            psycopg.errors.RaiseException, match="does not match the database-computed"
        ) as excinfo:
            refusing.publish()
        assert excinfo.value.sqlstate == "P0001"
        _assert_refused_atomically(serving, refusing.run_id, refusing.batch_id)

    def test_incorrect_declared_naive_wmape_refused(self, serving_warehouse):
        serving = serving_warehouse
        refusing = _RefusingPublication(serving, declared_overrides={"seasonal_naive": 1.0})
        with pytest.raises(
            psycopg.errors.RaiseException, match="does not match the database-computed"
        ):
            refusing.publish()
        _assert_refused_atomically(serving, refusing.run_id, refusing.batch_id)

    def test_manipulated_staged_actuals_refused(self, serving_warehouse):
        # the staged actuals are training-supplied; the trusted snapshot is the
        # source of truth - a manipulated actual can never make a candidate
        # eligible (the metrics are recomputed against trusted values)
        serving = serving_warehouse

        def tamper(lines):
            lines.loc[lines.index[0], "actual_demand"] = (
                lines.loc[lines.index[0], "actual_demand"] + 7.0
            )
            return lines

        refusing = _RefusingPublication(serving, tamper=tamper)
        with pytest.raises(
            psycopg.errors.RaiseException, match="diverges from the trusted feature snapshot"
        ):
            refusing.publish()
        _assert_refused_atomically(serving, refusing.run_id, refusing.batch_id)


class TestEvaluationPopulationRefusals:
    def test_equal_counts_with_shifted_keys_refused(self, serving_warehouse):
        # equal row counts, different evaluation keys: one ridge line moves to
        # another in-panel product - missing and duplicate keys, refused
        serving = serving_warehouse

        def tamper(lines):
            ridge = lines["model_name"] == "ridge_log1p"
            first = lines[ridge].index[0]
            other_product = lines.loc[lines.index[-1], "product_code"]
            lines.loc[first, "product_code"] = other_product
            return lines

        refusing = _RefusingPublication(serving, tamper=tamper)
        with pytest.raises(psycopg.errors.RaiseException, match="missing trusted snapshot key"):
            refusing.publish()
        _assert_refused_atomically(serving, refusing.run_id, refusing.batch_id)

    def test_missing_key_refused(self, serving_warehouse):
        serving = serving_warehouse
        refusing = _RefusingPublication(serving, tamper=lambda lines: lines.drop(lines.index[0]))
        with pytest.raises(psycopg.errors.RaiseException, match="missing trusted snapshot key"):
            refusing.publish()
        _assert_refused_atomically(serving, refusing.run_id, refusing.batch_id)

    def test_unexpected_key_refused(self, serving_warehouse):
        serving = serving_warehouse

        def add_unexpected(lines):
            extra = lines.iloc[[0]].copy()
            extra["product_code"] = "ZZZ_NOT_IN_PANEL"
            return pd.concat([lines, extra], ignore_index=True)

        refusing = _RefusingPublication(serving, tamper=add_unexpected)
        with pytest.raises(psycopg.errors.RaiseException, match="outside the trusted snapshot"):
            refusing.publish()
        _assert_refused_atomically(serving, refusing.run_id, refusing.batch_id)

    def test_duplicate_keys_refused(self, serving_warehouse):
        serving = serving_warehouse
        refusing = _RefusingPublication(
            serving, tamper=lambda lines: pd.concat([lines, lines.iloc[[0]]], ignore_index=True)
        )
        with pytest.raises(psycopg.errors.RaiseException, match="duplicate"):
            refusing.publish()
        _assert_refused_atomically(serving, refusing.run_id, refusing.batch_id)

    def test_inconsistent_evaluation_window_refused(self, serving_warehouse):
        serving = serving_warehouse
        refusing = _RefusingPublication(serving, shift_test_end_days=31)
        with pytest.raises(
            psycopg.errors.RaiseException, match="does not match the trusted snapshot split"
        ):
            refusing.publish()
        _assert_refused_atomically(serving, refusing.run_id, refusing.batch_id)


class TestFvaAndInvalidMetrics:
    def test_inconsistent_declared_fva_refused(self, serving_warehouse):
        serving = serving_warehouse
        # self-consistent wmape declarations (they pass the wmape check), with a
        # hand-built FVA that contradicts them
        computed = None
        conn = _connect_role(serving, "role_training")
        snapshot = train.load_snapshot(conn)
        conn.close()
        scored, is_train, predictions, _models = train.fit_models(snapshot)
        computed = _recomputed_wmape(scored, is_train, predictions)
        metrics = json.dumps(
            {
                "seasonal_naive": {"wmape_test": round(computed["seasonal_naive"], 4)},
                "ridge_log1p": {
                    "wmape_test": round(computed["ridge_log1p"], 4),
                    "fva": 99.0,
                },
                "hist_gradient_boosting": {
                    "wmape_test": round(computed["hist_gradient_boosting"], 4),
                    "fva": round(
                        computed["hist_gradient_boosting"] - computed["seasonal_naive"], 4
                    ),
                },
            }
        )
        refusing = _RefusingPublication(serving, metrics_json=metrics)
        with pytest.raises(psycopg.errors.RaiseException, match="declared fva"):
            refusing.publish()
        _assert_refused_atomically(serving, refusing.run_id, refusing.batch_id)

    def test_invalid_metrics_refused(self, serving_warehouse):
        serving = serving_warehouse
        conn = _connect_role(serving, "role_training")
        snapshot = train.load_snapshot(conn)
        conn.close()
        scored, is_train, predictions, _models = train.fit_models(snapshot)
        computed = _recomputed_wmape(scored, is_train, predictions)
        # non-finite declared metric
        metrics = json.dumps(
            {
                "seasonal_naive": {"wmape_test": round(computed["seasonal_naive"], 4)},
                "ridge_log1p": {"wmape_test": "NaN", "fva": 0.0},
                "hist_gradient_boosting": {
                    "wmape_test": round(computed["hist_gradient_boosting"], 4),
                    "fva": 0.0,
                },
            }
        )
        refusing = _RefusingPublication(serving, metrics_json=metrics)
        with pytest.raises(psycopg.errors.RaiseException, match="NULL, non-finite or negative"):
            refusing.publish()
        _assert_refused_atomically(serving, refusing.run_id, refusing.batch_id)
        # NULL declared metric
        metrics = json.dumps(
            {
                "seasonal_naive": {"wmape_test": round(computed["seasonal_naive"], 4)},
                "ridge_log1p": {"wmape_test": None, "fva": 0.0},
                "hist_gradient_boosting": {
                    "wmape_test": round(computed["hist_gradient_boosting"], 4),
                    "fva": 0.0,
                },
            }
        )
        refusing = _RefusingPublication(serving, metrics_json=metrics)
        with pytest.raises(psycopg.errors.RaiseException, match="wmape_test missing"):
            refusing.publish()
        _assert_refused_atomically(serving, refusing.run_id, refusing.batch_id)


class TestToleranceAndAuthoritativeStorage:
    def test_tolerance_boundary_and_computed_values_are_stored(self, serving_warehouse):
        serving = serving_warehouse
        conn = _connect_role(serving, "role_training")
        snapshot = train.load_snapshot(conn)
        conn.close()
        scored, is_train, predictions, _models = train.fit_models(snapshot)
        computed = _recomputed_wmape(scored, is_train, predictions)

        # within the documented 0.01 tolerance: the publication SUCCEEDS and the
        # STORED metrics are the database-computed values, not the declared ones
        published = _publish_within_tolerance(serving, computed, offset=0.005)
        admin = _admin(serving)
        stored = admin.execute(
            "select wmape_test from forecast_output.forecast_runs "
            "where run_id = %s and model_name = 'hist_gradient_boosting'",
            (published["run_id"],),
        ).fetchone()[0]
        assert abs(float(stored) - computed["hist_gradient_boosting"]) < 1e-6
        assert abs(float(stored) - (computed["hist_gradient_boosting"] + 0.005)) > 0.001
        registry_wmape, registry_fva = admin.execute(
            "select wmape_test, fva from forecast_output.model_registry "
            "where run_id = %s and model_name = 'hist_gradient_boosting'",
            (published["run_id"],),
        ).fetchone()
        assert abs(float(registry_wmape) - computed["hist_gradient_boosting"]) < 1e-6
        assert (
            abs(
                float(registry_fva)
                - (computed["hist_gradient_boosting"] - computed["seasonal_naive"])
            )
            < 1e-6
        )
        admin.close()

        # beyond the tolerance: refused
        refusing = _RefusingPublication(
            serving,
            declared_overrides={
                "hist_gradient_boosting": computed["hist_gradient_boosting"] + 0.02
            },
        )
        with pytest.raises(
            psycopg.errors.RaiseException, match="does not match the database-computed"
        ):
            refusing.publish()
        _assert_refused_atomically(serving, refusing.run_id, refusing.batch_id)


def _publish_within_tolerance(serving, computed, offset):
    """Publish with a declared candidate wmape deliberately offset from the
    database-computed value by `offset` (within the tolerance -> succeeds)."""
    conn = _connect_role(serving, "role_training")
    snapshot = train.load_snapshot(conn)
    scored, is_train, predictions, models = train.fit_models(snapshot)
    periods = train.split_periods(snapshot)
    provenance = serving["clean_provenance"]
    run_id = train.new_run_id()
    runs, lines = train.build_run_frames(scored, is_train, predictions, run_id)
    runs.loc[:, "wmape_test"] = runs["model_name"].map(
        {**computed, "hist_gradient_boosting": computed["hist_gradient_boosting"] + offset}
    )
    artifacts = [
        train.artifact_envelope(run_id, "ridge_log1p", models["ridge_log1p"], train.FEATURES),
        train.artifact_envelope(
            run_id, "hist_gradient_boosting", models["hist_gradient_boosting"], train.FEATURES
        ),
    ]
    train.publish_training_results(
        conn, runs, lines, artifacts, provenance, periods, initiated_by="it-tolerance"
    )
    conn.close()
    return {"run_id": run_id}


class TestDegeneratePopulation:
    def test_zero_denominator_refused(self, empty_warehouse):
        # a degenerate evaluation population (the trusted test window sums to
        # zero actual demand) makes the metric undefined: the publication is
        # refused even though every other check would be satisfied
        serving = empty_warehouse
        admin = _admin(serving)
        admin.execute(
            "update marts.fct_feature_snapshot_monthly set target_order_demand = 0 "
            "where dataset_split = 'test'"
        )
        snapshot_rows = admin.execute(
            "select product_code, month, target_order_demand "
            "from marts.fct_feature_snapshot_monthly "
            "where dataset_split in ('train', 'test') order by month, product_code"
        ).fetchall()
        train_bounds = admin.execute(
            "select min(month), max(month) from marts.fct_feature_snapshot_monthly "
            "where dataset_split = 'train'"
        ).fetchone()
        test_bounds = admin.execute(
            "select min(month), max(month) from marts.fct_feature_snapshot_monthly "
            "where dataset_split = 'test'"
        ).fetchone()
        admin.close()

        run_id = f"run_degenerate_{uuid.uuid4().hex[:8]}"
        batch_id = f"batch_{run_id}"
        conn = _connect_role(serving, "role_training")
        model_bytes = io.BytesIO()
        joblib.dump({"kind": "degenerate"}, model_bytes)
        raw = model_bytes.getvalue()
        with conn.cursor() as cur:
            with cur.copy(
                "copy publication_staging.lines "
                "(batch_id, run_id, model_name, product_code, target_month, "
                "predicted_demand, actual_demand) from stdin"
            ) as copy:
                copy.set_types(["text", "text", "text", "text", "date", "float8", "float8"])
                for model_name in ("seasonal_naive", "ridge_log1p", "hist_gradient_boosting"):
                    for product_code, month, trusted_actual in snapshot_rows:
                        # actuals mirror the (zeroed) trusted snapshot exactly;
                        # predictions are irrelevant - the degenerate-denominator
                        # check fires before any metric is computed
                        copy.write_row(
                            (batch_id, run_id, model_name, product_code, month, 0.0, trusted_actual)
                        )
            for model_name in ("ridge_log1p", "hist_gradient_boosting"):
                cur.execute(
                    "insert into publication_staging.artifacts "
                    "(batch_id, run_id, model_name, artifact_b64, artifact_sha256, feature_list) "
                    "values (%s, %s, %s, %s, %s, %s::jsonb)",
                    (
                        batch_id,
                        run_id,
                        model_name,
                        base64.b64encode(raw).decode(),
                        hashlib.sha256(raw).hexdigest(),
                        json.dumps(train.FEATURES),
                    ),
                )
            metrics = json.dumps(
                {
                    "seasonal_naive": {"wmape_test": 0.0},
                    "ridge_log1p": {"wmape_test": 0.0, "fva": 0.0},
                    "hist_gradient_boosting": {"wmape_test": 0.0, "fva": 0.0},
                }
            )
            with pytest.raises(
                psycopg.errors.RaiseException,
                match="degenerate: test window sums to zero actual demand",
            ):
                cur.execute(
                    "select forecast_output.publish_training_run("
                    "%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s::jsonb, %s)",
                    (
                        batch_id,
                        run_id,
                        "0" * 64,
                        False,
                        "degenerate-snapshot",
                        train_bounds[0],
                        train_bounds[1],
                        test_bounds[0],
                        test_bounds[1],
                        "{}",
                        "0" * 64,
                        train.GENERATOR_VERSION,
                        metrics,
                        "it-degenerate",
                    ),
                )
        conn.close()
        assert _permanent_counts(serving, run_id) == {
            "forecast_runs": 0,
            "forecast_lines": 0,
            "model_registry": 0,
            "model_artifacts": 0,
        }
