import math
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from unittest.mock import patch
from uuid import UUID, uuid4

import numpy as np
import pytest
from scipy import stats

from ml_worker.risk import anomaly as anomaly_module
from ml_worker.risk import forecast as forecast_module
from ml_worker.risk.anomaly import (
    DIRECTION_DOWN,
    DIRECTION_UP,
    METHOD_DSPOT,
    METHOD_SPOT,
    SIGNAL_ABS_RETURN,
    SIGNAL_VARIANCE_SURPRISE,
    AnomalyError,
    MarketAnomalyDraft,
    _fit_gpd,
    anomaly_model_run,
    detect_daily_market_anomalies,
    evaluate_spot_vs_zscore,
    ewma_forecast_variances,
    grimshaw_gpd_mle,
    method_of_moments,
    run_dspot_stream,
    run_spot_stream,
    signal_methods,
    spot_threshold,
)
from ml_worker.risk.forecast import anomaly_step
from ml_worker.risk.series import VARIANCE_FLOOR, DailySeries
from ml_worker.risk.store import ChampionRun, ModelRunRecord


def make_anomaly_series(
    asset: str,
    end_day: date,
    length: int,
    seed: int = 81,
    last_return: float | None = None,
    last_rv_multiplier: float = 1.0,
) -> DailySeries:
    rng = np.random.default_rng(seed)
    start_day = end_day - timedelta(days=length - 1)
    days = tuple(start_day + timedelta(days=offset) for offset in range(length))
    returns = rng.normal(0.0, 0.02, size=length)
    realized = np.maximum(returns**2 * rng.uniform(0.8, 1.3, size=length), VARIANCE_FLOOR)
    if last_return is not None:
        returns[-1] = last_return
        realized[-1] = max(last_return * last_return * last_rv_multiplier, VARIANCE_FLOOR)
    else:
        realized[-1] = max(realized[-1] * last_rv_multiplier, VARIANCE_FLOOR)
    return DailySeries(asset, days, returns, realized, realized)


def test_grimshaw_gpd_mle_on_exponential_pareto_and_mom_fallback():
    rng = np.random.default_rng(901)
    exp_peaks = rng.exponential(scale=0.03, size=1000)
    gamma_exp, sigma_exp = grimshaw_gpd_mle(exp_peaks)
    assert abs(gamma_exp) < 0.12
    assert sigma_exp == pytest.approx(0.03, rel=0.15)

    pareto_peaks = stats.genpareto.rvs(c=0.35, scale=0.02, size=1500, random_state=902)
    gamma_p, sigma_p = grimshaw_gpd_mle(pareto_peaks)
    scipy_gamma, _, scipy_sigma = stats.genpareto.fit(pareto_peaks, floc=0.0)
    assert gamma_p == pytest.approx(scipy_gamma, abs=0.03)
    assert sigma_p == pytest.approx(scipy_sigma, rel=0.05)

    mom_gamma, mom_sigma = method_of_moments(pareto_peaks)
    mean = float(np.mean(pareto_peaks))
    variance = float(np.var(pareto_peaks))
    ratio = mean * mean / variance
    assert mom_gamma == pytest.approx(0.5 * (1.0 - ratio), abs=1e-12)
    assert mom_sigma == pytest.approx(0.5 * mean * (ratio + 1.0), abs=1e-12)

    with patch.object(anomaly_module, "_log_likelihood", return_value=-math.inf):
        fb_gamma, fb_sigma, used_fallback = _fit_gpd(pareto_peaks)
    assert used_fallback is True
    assert fb_gamma == pytest.approx(mom_gamma, abs=1e-12)
    assert fb_sigma == pytest.approx(mom_sigma, abs=1e-12)

    with pytest.raises(AnomalyError):
        grimshaw_gpd_mle([])
    with pytest.raises(AnomalyError):
        grimshaw_gpd_mle([0.0, 1.0])
    with pytest.raises(AnomalyError):
        method_of_moments(np.array([1.0, 1.0, 1.0]))


def test_spot_threshold_exponential_limit_is_continuous():
    t, sigma, q, n, n_t = 0.05, 0.02, 0.01, 250, 15
    exact_exp = spot_threshold(t, 0.0, sigma, q, n, n_t)
    near_zero = spot_threshold(t, 1e-10, sigma, q, n, n_t)
    expected = t - sigma * math.log(q * n / n_t)
    assert exact_exp == pytest.approx(expected, abs=1e-12)
    assert near_zero == pytest.approx(expected, abs=1e-12)

    above = spot_threshold(t, 1e-6, sigma, q, n, n_t)
    below = spot_threshold(t, -1e-6, sigma, q, n, n_t)
    assert above == pytest.approx(expected, abs=1e-5)
    assert below == pytest.approx(expected, abs=1e-5)

    with pytest.raises(AnomalyError):
        spot_threshold(t, 0.1, sigma, q, 0, n_t)
    with pytest.raises(AnomalyError):
        spot_threshold(t, 0.1, sigma, q, n, 0)


def test_spot_stream_excludes_anomalies_from_peaks_and_count():
    rng = np.random.default_rng(903)
    base = np.abs(rng.normal(0.0, 0.02, size=310))
    stream_values = base.copy()
    spike_index = 270
    stream_values[spike_index] = 1.5
    stream_values[spike_index + 1] = 0.005

    stream = run_spot_stream(stream_values, n0=250, q=0.01)
    assert stream.alarms[spike_index]
    assert not stream.alarms[spike_index + 1]
    assert stream.thresholds[spike_index + 1] == pytest.approx(stream.thresholds[spike_index], abs=1e-15)

    without_spike = np.delete(stream_values, spike_index)
    reference = run_spot_stream(without_spike, n0=250, q=0.01)
    np.testing.assert_allclose(
        stream.thresholds[spike_index + 1 :],
        reference.thresholds[spike_index:],
        atol=1e-12,
    )


def test_dspot_stream_excludes_anomalies_from_drift_window():
    rng = np.random.default_rng(904)
    length = 340
    drift = np.linspace(0.01, 0.06, length)
    values = drift + np.abs(rng.normal(0.0, 0.005, size=length))
    spike_index = 290
    values[spike_index] = 2.0
    values[spike_index + 1] = drift[spike_index + 1] + 0.002

    stream = run_dspot_stream(values, d=20, n0=250, q=0.01)
    assert stream.alarms[spike_index]
    assert not stream.alarms[spike_index + 1]
    assert stream.thresholds[spike_index + 1] == pytest.approx(stream.thresholds[spike_index], abs=1e-15)

    without_spike = np.delete(values, spike_index)
    reference = run_dspot_stream(without_spike, d=20, n0=250, q=0.01)
    np.testing.assert_allclose(
        stream.thresholds[spike_index + 1 :],
        reference.thresholds[spike_index:],
        atol=1e-12,
    )


def test_detect_daily_market_anomalies_directions_signals_and_short_coin_boundary():
    day = date(2026, 12, 19)
    run_id = uuid4()

    up_series = make_anomaly_series("BTC", day, 360, seed=910, last_return=0.35, last_rv_multiplier=25.0)
    up_variances = ewma_forecast_variances(up_series.returns)
    up_drafts = detect_daily_market_anomalies(
        up_series,
        up_variances,
        day,
        run_id,
        {SIGNAL_ABS_RETURN: METHOD_SPOT, SIGNAL_VARIANCE_SURPRISE: METHOD_SPOT},
    )
    by_signal = {draft.signal: draft for draft in up_drafts}
    assert SIGNAL_ABS_RETURN in by_signal
    assert by_signal[SIGNAL_ABS_RETURN].direction == DIRECTION_UP
    assert by_signal[SIGNAL_ABS_RETURN].excess_ratio >= 1.0
    assert by_signal[SIGNAL_ABS_RETURN].observed_value == pytest.approx(0.35)
    assert SIGNAL_VARIANCE_SURPRISE in by_signal
    assert by_signal[SIGNAL_VARIANCE_SURPRISE].direction is None
    assert by_signal[SIGNAL_VARIANCE_SURPRISE].excess_ratio >= 1.0

    down_series = make_anomaly_series("ETH", day, 360, seed=911, last_return=-0.4)
    down_variances = ewma_forecast_variances(down_series.returns)
    down_drafts = detect_daily_market_anomalies(
        down_series,
        down_variances,
        day,
        run_id,
        {SIGNAL_ABS_RETURN: METHOD_DSPOT, SIGNAL_VARIANCE_SURPRISE: METHOD_DSPOT},
    )
    abs_down = [draft for draft in down_drafts if draft.signal == SIGNAL_ABS_RETURN]
    assert len(abs_down) == 1
    assert abs_down[0].direction == DIRECTION_DOWN
    assert abs_down[0].method == METHOD_DSPOT

    medium_series = make_anomaly_series("SOL", day, 285, seed=912, last_return=0.4, last_rv_multiplier=30.0)
    medium_variances = ewma_forecast_variances(medium_series.returns)
    medium_drafts = detect_daily_market_anomalies(
        medium_series,
        medium_variances,
        day,
        run_id,
        {SIGNAL_ABS_RETURN: METHOD_DSPOT, SIGNAL_VARIANCE_SURPRISE: METHOD_DSPOT},
    )
    assert [draft.signal for draft in medium_drafts] == [SIGNAL_ABS_RETURN]

    with pytest.raises(AnomalyError):
        detect_daily_market_anomalies(up_series, up_variances, day + timedelta(days=1), run_id)


def test_evaluate_spot_vs_zscore_model_run_and_anomaly_step_isolation():
    day = date(2026, 12, 19)
    series = make_anomaly_series("BTC", day, 500, seed=920, last_return=-0.35)
    variances = ewma_forecast_variances(series.returns)
    evaluation = evaluate_spot_vs_zscore(series, variances)
    assert evaluation[SIGNAL_ABS_RETURN]["selected"] in (METHOD_SPOT, METHOD_DSPOT)
    assert evaluation[SIGNAL_VARIANCE_SURPRISE]["selected"] in (METHOD_SPOT, METHOD_DSPOT)

    record = anomaly_model_run(series, "commit7c3")
    assert record.task == "market_anomaly"
    assert record.champion is True
    methods = signal_methods(record.params)
    assert methods[SIGNAL_ABS_RETURN] in (METHOD_SPOT, METHOD_DSPOT)
    assert methods[SIGNAL_VARIANCE_SURPRISE] in (METHOD_SPOT, METHOD_DSPOT)

    @dataclass
    class FakeAnomalyStore:
        latest: dict[str, ChampionRun] = field(default_factory=dict)
        runs: list[ModelRunRecord] = field(default_factory=list)
        anomalies: list[MarketAnomalyDraft] = field(default_factory=list)

        def hourly_closes(self, asset: str):
            return []

        def latest_anomaly_run(self, asset: str) -> ChampionRun | None:
            return self.latest.get(asset)

        def insert_model_runs(self, runs) -> list[UUID]:
            self.runs.extend(runs)
            return [uuid4() for _ in runs]

        def insert_market_anomalies(self, drafts) -> int:
            self.anomalies.extend(drafts)
            return len(drafts)

    valid_from = datetime(2026, 12, 20, 0, 0, tzinfo=UTC)
    now_value = datetime(2026, 12, 20, 0, 10, tzinfo=UTC)
    store = FakeAnomalyStore()

    def fake_daily(asset: str, _bars):
        if asset == "BROKEN":
            raise RuntimeError("boom")
        return series if asset == "BTC" else make_anomaly_series(asset, day, 100)

    with patch.object(forecast_module, "daily_series", side_effect=fake_daily):
        found = anomaly_step(store, ["BROKEN", "SHORT", "BTC"], valid_from, lambda: now_value, "c1")

    assert len(store.runs) == 1
    assert store.runs[0].asset == "BTC"
    assert len(found) >= 1
    assert all(item.asset == "BTC" for item in found)
