import json
import math
from datetime import date, timedelta
from unittest.mock import patch

import numpy as np
import pytest
from scipy import stats

from ml_worker.risk import evaluate as evaluate_cli
from ml_worker.risk.evaluate import (
    VAR_HORIZON,
    VAR_TASK,
    backtest_champion_var,
    model_run_records,
)
from ml_worker.risk.evaluation import EvaluationError, ForecastPath, HorizonResult, ModelScore
from ml_worker.risk.models import EWMA_LAMBDA, EWMA_WARMUP_DAYS
from ml_worker.risk.series import VARIANCE_FLOOR, DailySeries
from ml_worker.risk.store import PostgresHistoryStore
from ml_worker.risk.var import (
    ACI_GAMMA,
    ACI_MAX_ALPHA,
    ACI_MIN_ALPHA,
    LEVELS,
    MIN_RESIDUALS,
    VarError,
    backtest_var,
    coverage_test,
    estimate_var,
    ewma_standardized_residuals,
    next_alpha,
)


def synthetic_returns(length: int, seed: int = 702) -> np.ndarray:
    generator = np.random.default_rng(seed)
    returns = np.empty(length, dtype=float)
    sigma_squared = 0.0009
    for index in range(length):
        shock = generator.standard_t(df=6) / math.sqrt(6.0 / 4.0)
        value = math.sqrt(sigma_squared) * shock
        returns[index] = value
        sigma_squared = 0.00004 + 0.08 * value * value + 0.88 * sigma_squared
    return returns


def synthetic_daily_series(length: int, seed: int = 703) -> DailySeries:
    returns = synthetic_returns(length, seed=seed)
    days = tuple(date(2023, 1, 1) + timedelta(days=offset) for offset in range(length))
    realized = np.maximum(returns * returns, VARIANCE_FLOOR)
    return DailySeries("BTC", days, returns, realized, realized.copy())


def manual_log_likelihood(probability: float, hits: int, misses: int) -> float:
    total = 0.0
    if hits > 0:
        total += hits * math.log(probability)
    if misses > 0:
        total += misses * math.log1p(-probability)
    return total


def test_ewma_standardized_residuals_matches_manual_recursion_and_handles_edge_cases():
    assert len(ewma_standardized_residuals(np.array([], dtype=float))) == 0
    assert len(ewma_standardized_residuals(np.full(EWMA_WARMUP_DAYS, 0.01))) == 0

    returns = synthetic_returns(120, seed=101)
    actual = ewma_standardized_residuals(returns)
    assert len(actual) == len(returns) - EWMA_WARMUP_DAYS

    variance = float(np.mean(returns[:EWMA_WARMUP_DAYS] ** 2))
    expected = []
    for value in returns[EWMA_WARMUP_DAYS:]:
        if variance > 0.0:
            expected.append(value / math.sqrt(variance))
        variance = EWMA_LAMBDA * variance + (1.0 - EWMA_LAMBDA) * value * value
    assert np.allclose(actual, np.array(expected), rtol=1e-12, atol=1e-12)

    zero_warmup = np.concatenate(
        [np.zeros(EWMA_WARMUP_DAYS), np.array([0.01, -0.02, 0.03], dtype=float)]
    )
    shifted = ewma_standardized_residuals(zero_warmup)
    first_variance = (1.0 - EWMA_LAMBDA) * 0.01 * 0.01
    second_variance = EWMA_LAMBDA * first_variance + (1.0 - EWMA_LAMBDA) * 0.02 * 0.02
    assert np.allclose(
        shifted,
        np.array([-0.02 / math.sqrt(first_variance), 0.03 / math.sqrt(second_variance)]),
        rtol=1e-12,
        atol=1e-12,
    )


def test_estimate_var_computes_quantile_es_clamps_alpha_and_validates_inputs():
    residuals = np.linspace(-3.0, 2.0, MIN_RESIDUALS)

    with pytest.raises(VarError):
        estimate_var(residuals[:-1], 0.0004, 0.95)
    with pytest.raises(VarError):
        estimate_var(residuals, 0.0, 0.95)
    with pytest.raises(VarError):
        estimate_var(residuals, -0.01, 0.95)
    with pytest.raises(VarError):
        estimate_var(residuals, float("nan"), 0.95)
    with pytest.raises(VarError):
        estimate_var(residuals, float("inf"), 0.95)

    forecast_variance = 0.0009
    sigma = math.sqrt(forecast_variance)
    estimate_95 = estimate_var(residuals, forecast_variance, 0.95)
    expected_quantile = float(np.quantile(residuals, 0.05, method="linear"))
    expected_tail = residuals[residuals <= expected_quantile]
    assert estimate_95.level == 0.95
    assert estimate_95.alpha_used == pytest.approx(0.05, rel=1e-12)
    assert estimate_95.value_at_risk == pytest.approx(-expected_quantile * sigma, rel=1e-12)
    assert estimate_95.expected_shortfall == pytest.approx(
        -float(expected_tail.mean()) * sigma, rel=1e-12
    )
    assert estimate_95.expected_shortfall >= estimate_95.value_at_risk

    estimate_99 = estimate_var(residuals, forecast_variance, 0.99)
    assert estimate_99.value_at_risk > estimate_95.value_at_risk
    assert estimate_99.expected_shortfall >= estimate_99.value_at_risk

    low_clamped = estimate_var(residuals, forecast_variance, 0.95, alpha=0.0001)
    high_clamped = estimate_var(residuals, forecast_variance, 0.95, alpha=0.9)
    custom_alpha = estimate_var(residuals, forecast_variance, 0.95, alpha=0.10)
    assert low_clamped.alpha_used == ACI_MIN_ALPHA
    assert high_clamped.alpha_used == ACI_MAX_ALPHA
    assert custom_alpha.alpha_used == pytest.approx(0.10, rel=1e-12)
    assert low_clamped.value_at_risk > custom_alpha.value_at_risk > high_clamped.value_at_risk

    positive_only = np.linspace(0.5, 3.0, MIN_RESIDUALS)
    zero_floor = estimate_var(positive_only, forecast_variance, 0.95)
    assert zero_floor.value_at_risk == 0.0
    assert zero_floor.expected_shortfall == 0.0


def test_coverage_test_matches_kupiec_christoffersen_and_edge_cases():
    with pytest.raises(VarError):
        coverage_test([], 0.95)
    with pytest.raises(VarError):
        coverage_test([False], 0.95)

    spaced_exact = [index in {5, 19, 41, 63, 88} for index in range(100)]
    spaced_result = coverage_test(spaced_exact, 0.95)
    assert spaced_result.observations == 100
    assert spaced_result.violations == 5
    assert spaced_result.violation_rate == pytest.approx(0.05, rel=1e-12)
    assert spaced_result.kupiec_statistic == pytest.approx(0.0, abs=1e-12)
    assert spaced_result.kupiec_p_value == pytest.approx(1.0, abs=1e-12)
    assert spaced_result.independence_p_value > 0.05
    assert spaced_result.conditional_statistic == pytest.approx(
        spaced_result.kupiec_statistic + spaced_result.independence_statistic, rel=1e-12
    )
    assert spaced_result.conditional_p_value == pytest.approx(
        float(stats.chi2.sf(spaced_result.conditional_statistic, df=2)), rel=1e-12
    )

    clustered = [index in {20, 21, 22, 23, 24} for index in range(100)]
    clustered_result = coverage_test(clustered, 0.95)
    assert clustered_result.kupiec_statistic == pytest.approx(0.0, abs=1e-12)
    assert clustered_result.kupiec_p_value == pytest.approx(1.0, abs=1e-12)
    assert clustered_result.independence_statistic > 10.0
    assert clustered_result.independence_p_value < 0.001
    assert clustered_result.conditional_p_value < 0.001

    zero_hits = coverage_test([False] * 50, 0.95)
    expected_zero_kupiec = -2.0 * manual_log_likelihood(0.05, 0, 50)
    assert zero_hits.violations == 0
    assert zero_hits.kupiec_statistic == pytest.approx(expected_zero_kupiec, rel=1e-12)
    assert zero_hits.kupiec_p_value == pytest.approx(
        float(stats.chi2.sf(expected_zero_kupiec, df=1)), rel=1e-12
    )
    assert zero_hits.independence_statistic == pytest.approx(0.0, abs=1e-12)
    assert zero_hits.independence_p_value == pytest.approx(1.0, abs=1e-12)
    assert 0.0 <= zero_hits.kupiec_p_value <= 1.0
    assert 0.0 <= zero_hits.independence_p_value <= 1.0
    assert 0.0 <= zero_hits.conditional_p_value <= 1.0

    all_hits = coverage_test([True] * 10, 0.95)
    expected_all_kupiec = -2.0 * manual_log_likelihood(0.05, 10, 0)
    assert all_hits.violations == 10
    assert all_hits.kupiec_statistic == pytest.approx(expected_all_kupiec, rel=1e-12)
    assert all_hits.independence_statistic == pytest.approx(0.0, abs=1e-12)
    assert all_hits.independence_p_value == pytest.approx(1.0, abs=1e-12)

    high_rate = [index % 5 == 0 for index in range(100)]
    high_result = coverage_test(high_rate, 0.95)
    expected_high_kupiec = -2.0 * (
        manual_log_likelihood(0.05, 20, 80) - manual_log_likelihood(0.20, 20, 80)
    )
    assert high_result.kupiec_statistic == pytest.approx(expected_high_kupiec, rel=1e-12)
    assert high_result.kupiec_p_value < 0.001
    assert high_result.conditional_p_value < 0.001


def test_next_alpha_tracks_aci_updates_and_clamps_bounds():
    assert next_alpha([], 0.95) == pytest.approx(0.05, rel=1e-12)
    assert next_alpha([True], 0.95, gamma=0.01) == pytest.approx(
        0.05 + 0.01 * (0.05 - 1.0), rel=1e-12
    )
    assert next_alpha([False], 0.95, gamma=0.01) == pytest.approx(
        0.05 + 0.01 * 0.05, rel=1e-12
    )
    assert next_alpha([True] * 200, 0.95, gamma=0.01) == ACI_MIN_ALPHA
    assert next_alpha([False] * 5000, 0.95, gamma=0.01) == ACI_MAX_ALPHA


def test_backtest_var_has_no_future_leakage_and_matches_aci_step_by_step():
    returns = synthetic_returns(420, seed=314)
    origins = np.arange(320, 420)
    forecasts = np.full(len(origins), 0.0009, dtype=float)

    with pytest.raises(VarError):
        backtest_var(returns, origins, forecasts[:-1], 0.95)
    with pytest.raises(VarError):
        backtest_var(returns, np.array([100, 101]), np.array([0.001, 0.001]), 0.95)
    with pytest.raises(VarError):
        backtest_var(returns, np.array([-1, 350]), np.array([0.001, 0.001]), 0.95)
    with pytest.raises(VarError):
        backtest_var(returns, np.array([350, len(returns)]), np.array([0.001, 0.001]), 0.95)
    with pytest.raises(VarError):
        backtest_var(returns, origins, forecasts, 1.0)
    with pytest.raises(VarError):
        backtest_var(returns, origins, forecasts, 0.95, gamma=-0.01)

    backtest = backtest_var(returns, origins, forecasts, 0.95, gamma=ACI_GAMMA)
    assert len(backtest.estimates) == len(origins)
    assert len(backtest.violations) == len(origins)

    for step, origin in enumerate(origins):
        expected_alpha = next_alpha(backtest.violations[:step], 0.95, gamma=ACI_GAMMA)
        assert backtest.estimates[step].alpha_used == pytest.approx(expected_alpha, rel=1e-12)
        expected_hit = bool(returns[int(origin)] < -backtest.estimates[step].value_at_risk)
        assert bool(backtest.violations[step]) is expected_hit

    split_step = 40
    split_origin = int(origins[split_step])
    mutated_returns = returns.copy()
    mutated_returns[split_origin:] = -5.0
    mutated_backtest = backtest_var(mutated_returns, origins, forecasts, 0.95, gamma=ACI_GAMMA)
    assert mutated_backtest.estimates[:split_step] == backtest.estimates[:split_step]
    assert np.array_equal(mutated_backtest.violations[:split_step], backtest.violations[:split_step])
    assert bool(mutated_backtest.violations[split_step]) is True
    assert mutated_backtest.estimates[split_step + 1].alpha_used < backtest.estimates[
        split_step
    ].alpha_used

    metrics = backtest.metrics()
    encoded = json.dumps(metrics, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["level"] == 0.95
    assert decoded["observations"] == len(origins)
    assert decoded["violations"] == int(backtest.violations.sum())
    assert decoded["expected_rate"] == pytest.approx(0.05, rel=1e-12)
    assert decoded["mean_var"] > 0.0
    for key in (
        "kupiec_statistic",
        "kupiec_p_value",
        "christoffersen_statistic",
        "christoffersen_p_value",
        "conditional_statistic",
        "conditional_p_value",
    ):
        assert key in decoded and decoded[key] is not None


def test_backtest_champion_var_model_run_records_and_cli_var_error_handling():
    series = synthetic_daily_series(746, seed=777)
    origins = np.arange(381, 746)
    forecasts = np.full(len(origins), 0.001, dtype=float)
    realized = series.realized_variance[origins]

    seven_day_path = ForecastPath("har_rv", 2, 7, origins, forecasts, realized, failed=0)
    with pytest.raises(EvaluationError):
        backtest_champion_var(series, seven_day_path)

    one_day_path = ForecastPath("har_rv", 2, VAR_HORIZON, origins, forecasts, realized, failed=0)
    backtests = backtest_champion_var(series, one_day_path)
    assert [item.level for item in backtests] == list(LEVELS)
    assert backtests[1].metrics()["mean_var"] >= backtests[0].metrics()["mean_var"]

    score = ModelScore(
        model="har_rv",
        complexity=2,
        horizon=VAR_HORIZON,
        days=len(origins),
        qlike=0.25,
        mse=0.001,
        mz_alpha=0.0,
        mz_beta=1.0,
        mz_r2=0.5,
        failed=0,
    )
    horizon_result = HorizonResult(horizon=VAR_HORIZON, scores=(score,), champion="har_rv")
    with pytest.raises(EvaluationError):
        model_run_records(
            series,
            [(horizon_result, {"har_rv": {"window": 22}}, one_day_path)],
            commit="commit72",
            var_backtests=backtests,
            var_model="",
        )
    records = model_run_records(
        series,
        [(horizon_result, {"har_rv": {"window": 22}}, one_day_path)],
        commit="commit72",
        var_backtests=backtests,
        var_model="fhs_aci_har_rv",
    )
    var_records = [record for record in records if record.task == VAR_TASK]
    assert len(var_records) == 2
    for record, backtest in zip(var_records, backtests, strict=True):
        assert record.model == "fhs_aci_har_rv"
        assert record.asset == "BTC"
        assert record.horizon_days == VAR_HORIZON
        assert record.champion is True
        assert record.git_commit == "commit72"
        assert len(record.data_snapshot) == 32
        assert record.params == {
            "method": "filtered_historical_simulation",
            "residual_filter": "ewma",
            "adaptive_conformal_gamma": ACI_GAMMA,
            "level": backtest.level,
        }
        assert record.metrics["level"] == backtest.level
        json.dumps(record.params, allow_nan=False)
        json.dumps(record.metrics, allow_nan=False)

    class FakeStore:
        def __init__(self) -> None:
            self.closed = False
            self.saved = []

        def hourly_closes(self, asset: str):
            return []

        def insert_model_runs(self, runs):
            self.saved.extend(runs)

        def close(self) -> None:
            self.closed = True

    store = FakeStore()
    with (
        patch.object(PostgresHistoryStore, "connect", return_value=store),
        patch.object(evaluate_cli, "daily_series", return_value=series),
        patch.object(
            evaluate_cli,
            "evaluate_series",
            return_value=[(horizon_result, {"har_rv": {}}, one_day_path)],
        ),
        patch.object(
            evaluate_cli,
            "backtest_champion_var",
            side_effect=VarError("simulated var failure"),
        ),
    ):
        assert evaluate_cli.main(["--asset", "BTC"]) == evaluate_cli.EXIT_ASSET_FAILED
    assert store.saved == []
    assert store.closed is True
