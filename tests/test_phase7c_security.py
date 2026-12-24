import re
import uuid
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from ml_worker.risk.anomaly import (
    AnomalyError,
    grimshaw_gpd_mle,
    run_dspot_stream,
    run_spot_stream,
    spot_threshold,
)
from ml_worker.risk.covariance import (
    CorrelationSnapshotDraft,
    CovarianceError,
    fit_dcc_garch,
    ledoit_wolf_constant_corr,
    project_to_psd_correlation,
    standardize_returns,
    unpack_upper_triangle,
)
from ml_worker.risk.regime import (
    RegimeError,
    RegimeSnapshotDraft,
    model_from_params,
)
from ml_worker.risk.store import (
    MAX_SNAPSHOT_METADATA_BYTES,
    MAX_STATE_PROBS_BYTES,
    HistoryStoreError,
    PostgresHistoryStore,
)

ML_SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "ml_worker"
RISK_ROOT = ML_SRC_ROOT / "risk"


class _DummyCursor:
    rowcount = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def execute(self, query, params=None):
        raise AssertionError(f"DB execute should not be reached: {query}")


class _DummyConnection:
    def cursor(self):
        return _DummyCursor()

    def commit(self):
        pass

    def rollback(self):
        pass


def test_portofolio_ml_contains_zero_ecod_transaction_rules_or_private_table_references():
    forbidden_ecod_or_tx = re.compile(
        r"\b(ecod|ecod_scores|transaction_anomaly_confirmations|transaction_anomalies|"
        r"price_deviation|excessive_fee|near_duplicate|reconciliation_resolutions)\b",
        re.IGNORECASE,
    )
    for path in sorted(ML_SRC_ROOT.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        match = forbidden_ecod_or_tx.search(source)
        assert match is None, f"forbidden ECOD/transaction reference {match.group(0)!r} in {path}"

    forbidden_private_tables = re.compile(
        r"\b(FROM|JOIN|INTO|UPDATE|TABLE)\s+(public\.)?"
        r"(events|prices_1h|settings|proposals|exchange_fills|anchors|transaction_anomaly_confirmations)\b",
        re.IGNORECASE,
    )
    for path in sorted(RISK_ROOT.glob("*.py")):
        source = path.read_text(encoding="utf-8")
        match = forbidden_private_tables.search(source)
        assert match is None, f"private table SQL reference {match.group(0)!r} in {path}"

    cov_eval_source = (RISK_ROOT / "covariance_eval.py").read_text(encoding="utf-8")
    for token in ("events", "amount_usd", "balance", "holdings", "transaction_anomaly"):
        assert token not in cov_eval_source.lower(), f"covariance_eval.py must not touch {token}"


def test_covariance_rejects_nan_inf_non_finite_and_oversized_snapshot_metadata():
    with pytest.raises(CovarianceError):
        standardize_returns(np.full((40, 2), np.nan))
    with pytest.raises(CovarianceError):
        standardize_returns(np.full((40, 2), np.inf))
    with pytest.raises(CovarianceError):
        ledoit_wolf_constant_corr(np.zeros((60, 2)))
    with pytest.raises(CovarianceError):
        ledoit_wolf_constant_corr(np.full((60, 2), np.nan))
    with pytest.raises(CovarianceError):
        fit_dcc_garch(np.full((60, 2), np.nan), np.eye(2))
    with pytest.raises(CovarianceError):
        project_to_psd_correlation(np.array([[1.0, np.nan], [np.nan, 1.0]]))
    with pytest.raises(CovarianceError):
        project_to_psd_correlation(np.array([[1.0, np.inf], [np.inf, 1.0]]))
    with pytest.raises(CovarianceError):
        unpack_upper_triangle(2, [np.nan])
    with pytest.raises(CovarianceError):
        unpack_upper_triangle(2, [1.5])

    non_psd = np.array([[1.0, -0.9, -0.9], [-0.9, 1.0, -0.9], [-0.9, -0.9, 1.0]])
    projected, smallest, changed = project_to_psd_correlation(non_psd)
    assert changed is True
    assert smallest < 0.0
    assert np.allclose(projected, projected.T)
    assert np.allclose(np.diag(projected), 1.0)
    assert float(np.linalg.eigvalsh(projected).min()) > 0.0

    store = PostgresHistoryStore(_DummyConnection())
    base = CorrelationSnapshotDraft(
        as_of_date=date(2026, 12, 19),
        model_run_id=uuid.uuid4(),
        method="lw_cc",
        assets=("AAA", "BBB"),
        asset_tiers=("core", "core"),
        matrix_upper=(0.5,),
        fallback_reason=None,
        metadata={"bad": float("nan")},
    )
    with pytest.raises(HistoryStoreError):
        store.insert_correlation_snapshot(base)

    oversized = CorrelationSnapshotDraft(
        as_of_date=date(2026, 12, 19),
        model_run_id=uuid.uuid4(),
        method="lw_cc",
        assets=("AAA", "BBB"),
        asset_tiers=("core", "core"),
        matrix_upper=(0.5,),
        fallback_reason=None,
        metadata={"blob": "x" * MAX_SNAPSHOT_METADATA_BYTES},
    )
    with pytest.raises(HistoryStoreError):
        store.insert_correlation_snapshot(oversized)


def test_regime_rejects_corrupt_stored_params_bool_masquerading_and_oversized_state_probs():
    valid_scaler = {"mean": [0.0] * 6, "scale": [1.0] * 6}
    corrupt_payloads = [
        {"method": "unknown_model", "standardizer": valid_scaler, "model": {}},
        {"method": "vol_threshold_k2", "standardizer": valid_scaler, "model": {"threshold": float("nan")}},
        {"method": "vol_threshold_k2", "standardizer": valid_scaler, "model": {"threshold": True}},
        {
            "method": "vol_threshold_k2",
            "standardizer": {"mean": ["not-a-number"] * 6, "scale": [1.0] * 6},
            "model": {"threshold": 0.5},
        },
        {
            "method": "vol_threshold_k2",
            "standardizer": {"mean": [0.0] * 6, "scale": [0.0] * 6},
            "model": {"threshold": 0.5},
        },
        {
            "method": "jump_model_k2",
            "jump_penalty": True,
            "standardizer": valid_scaler,
            "model": {"centers": [[0.0] * 6, [1.0] * 6]},
        },
        {
            "method": "jump_model_k2",
            "jump_penalty": -1.0,
            "standardizer": valid_scaler,
            "model": {"centers": [[0.0] * 6, [1.0] * 6]},
        },
        {
            "method": "jump_model_k2",
            "jump_penalty": float("inf"),
            "standardizer": valid_scaler,
            "model": {"centers": [[0.0] * 6, [1.0] * 6]},
        },
        {
            "method": "hmm_causal_k2",
            "standardizer": valid_scaler,
            "model": {
                "means": [[0.0] * 6, [1.0] * 6],
                "variances": [[1.0] * 6, [1.0] * 6],
                "transition": [[0.0, 1.0], [1.0, 0.0]],
                "initial": [0.5, 0.5],
            },
        },
    ]
    for payload in corrupt_payloads:
        with pytest.raises(RegimeError):
            model_from_params(payload)

    store = PostgresHistoryStore(_DummyConnection())
    nan_probs = RegimeSnapshotDraft(
        as_of_date=date(2026, 12, 19),
        asset="BTC",
        model_run_id=uuid.uuid4(),
        method="jump_model_k2",
        state_count=2,
        state_label="stress",
        stress_prob=0.9,
        state_probs={"calm": 0.1, "stress": float("nan")},
        jump_penalty=10.0,
    )
    with pytest.raises(HistoryStoreError):
        store.insert_regime_snapshot(nan_probs)

    huge_probs = RegimeSnapshotDraft(
        as_of_date=date(2026, 12, 19),
        asset="BTC",
        model_run_id=uuid.uuid4(),
        method="jump_model_k2",
        state_count=2,
        state_label="stress",
        stress_prob=0.9,
        state_probs={"calm": 0.1, "stress": 0.9, "pad": "x" * MAX_STATE_PROBS_BYTES},
        jump_penalty=10.0,
    )
    with pytest.raises(HistoryStoreError):
        store.insert_regime_snapshot(huge_probs)


def test_anomaly_spot_dspot_reject_non_finite_and_invalid_parameters():
    with pytest.raises(AnomalyError):
        grimshaw_gpd_mle([])
    with pytest.raises(AnomalyError):
        grimshaw_gpd_mle([0.1, float("nan"), 0.2])
    with pytest.raises(AnomalyError):
        grimshaw_gpd_mle([0.1, -0.05, 0.2])
    with pytest.raises(AnomalyError):
        spot_threshold(1.0, 0.1, 0.2, 0.0, 250, 15)
    with pytest.raises(AnomalyError):
        spot_threshold(1.0, 0.1, 0.2, -0.01, 250, 15)
    with pytest.raises(AnomalyError):
        spot_threshold(1.0, 0.1, -0.2, 0.01, 250, 15)
    with pytest.raises(AnomalyError):
        run_spot_stream(np.full(300, np.nan))
    with pytest.raises(AnomalyError):
        run_dspot_stream(np.full(300, np.inf))
    with pytest.raises(AnomalyError):
        run_spot_stream(np.ones(300))

    now = datetime(2026, 12, 19, 0, 15, tzinfo=UTC)
    assert (now - timedelta(days=1)).date() == date(2026, 12, 18)
