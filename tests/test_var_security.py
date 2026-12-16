import json
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from ml_worker.risk.evaluate import (
    backtest_champion_var,
    evaluate_series,
    model_run_records,
)
from ml_worker.risk.evaluation import ForecastPath
from ml_worker.risk.models import EwmaModel
from ml_worker.risk.series import DailySeries
from ml_worker.risk.store import MAX_METRICS_BYTES, MAX_PARAMS_BYTES
from ml_worker.risk.var import (
    ACI_MAX_ALPHA,
    ACI_MIN_ALPHA,
    MIN_RESIDUALS,
    VarError,
    backtest_var,
    coverage_test,
    estimate_var,
    ewma_standardized_residuals,
    next_alpha,
)


def make_returns(count: int = 800, seed: int = 17) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 0.025, size=count)


def make_daily_series(count: int = 760, seed: int = 19) -> DailySeries:
    rng = np.random.default_rng(seed)
    start = datetime(2024, 1, 1, tzinfo=UTC).date()
    days = tuple(start + timedelta(days=offset) for offset in range(count))
    returns = rng.normal(0.0, 0.025, size=count)
    realized = np.maximum(rng.gamma(2.0, 0.0003, size=count), 1e-6)
    range_var = np.maximum(realized * rng.uniform(0.8, 1.2, size=count), 1e-6)
    return DailySeries("AAA", days, returns, realized, range_var)


def test_estimate_var_rejects_non_finite_residuals_bad_level_bad_alpha_and_bad_variance() -> None:
    good_residuals = make_returns(300, seed=1) / 0.025

    poisoned_nan = good_residuals.copy()
    poisoned_nan[10] = float("nan")
    poisoned_inf = good_residuals.copy()
    poisoned_inf[10] = float("-inf")

    for bad_residuals in (poisoned_nan, poisoned_inf, np.array([]), good_residuals[: MIN_RESIDUALS - 1]):
        with pytest.raises(VarError):
            estimate_var(bad_residuals, 0.0004, 0.95)

    for bad_variance in (0.0, -0.001, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(VarError):
            estimate_var(good_residuals, bad_variance, 0.95)

    for bad_level in (0.0, -0.5, 0.49, 1.0, 1.5, float("nan"), float("inf")):
        with pytest.raises(VarError):
            estimate_var(good_residuals, 0.0004, bad_level)

    for bad_alpha in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(VarError):
            estimate_var(good_residuals, 0.0004, 0.95, alpha=bad_alpha)

    est95 = estimate_var(good_residuals, 0.0004, 0.95)
    est99 = estimate_var(good_residuals, 0.0004, 0.99)
    assert est95.value_at_risk >= 0.0
    assert est95.expected_shortfall >= est95.value_at_risk
    assert est99.expected_shortfall >= est99.value_at_risk
    assert est99.value_at_risk >= est95.value_at_risk


def test_ewma_standardized_residuals_rejects_or_handles_non_finite_and_zero_returns() -> None:
    assert len(ewma_standardized_residuals(np.array([]))) == 0
    assert len(ewma_standardized_residuals(np.zeros(400))) == 0

    poisoned = make_returns(400, seed=2)
    poisoned[100] = float("nan")
    with pytest.raises(VarError):
        ewma_standardized_residuals(poisoned)

    inf_returns = make_returns(400, seed=3)
    inf_returns[5] = float("inf")
    with pytest.raises(VarError):
        ewma_standardized_residuals(inf_returns)


def test_coverage_test_rejects_invalid_levels_and_short_inputs_and_keeps_valid_p_values() -> None:
    for short in ([], [False], [True]):
        with pytest.raises(VarError):
            coverage_test(short, 0.95)

    for bad_level in (0.0, -0.1, 0.4, 1.0, 1.2, float("nan"), float("inf")):
        with pytest.raises(VarError):
            coverage_test([False, True, False, False], bad_level)

    for pattern in ([False] * 50, [True] * 50, [i % 10 == 0 for i in range(100)]):
        result = coverage_test(pattern, 0.95)
        for p_value in (
            result.kupiec_p_value,
            result.independence_p_value,
            result.conditional_p_value,
        ):
            assert np.isfinite(p_value)
            assert 0.0 <= p_value <= 1.0
        assert result.kupiec_statistic >= 0.0
        assert result.independence_statistic >= 0.0
        assert result.conditional_statistic >= 0.0


def test_backtest_var_prevents_future_leakage_and_rejects_out_of_bounds_or_poison_inputs() -> None:
    returns = make_returns(600, seed=5)
    origins = np.arange(400, 440)
    forecasts = np.full(len(origins), 0.0005)

    mutated = returns.copy()
    mutated[400:] = -0.95
    base = backtest_var(returns, origins, forecasts, 0.95)
    altered = backtest_var(mutated, origins, forecasts, 0.95)
    assert base.estimates[0] == altered.estimates[0]

    with pytest.raises(VarError):
        backtest_var(returns, origins, forecasts[:-1], 0.95)

    with pytest.raises(VarError):
        backtest_var(returns, np.array([-1, -2]), np.array([0.0005, 0.0005]), 0.95)

    with pytest.raises(VarError):
        backtest_var(returns, np.array([600, 601]), np.array([0.0005, 0.0005]), 0.95)

    for bad_gamma in (-0.01, 1.0, 2.0, float("nan"), float("inf")):
        with pytest.raises(VarError):
            backtest_var(returns, origins[:5], forecasts[:5], 0.95, gamma=bad_gamma)

    nan_return = returns.copy()
    nan_return[401] = float("nan")
    with pytest.raises(VarError):
        backtest_var(nan_return, origins[:5], forecasts[:5], 0.95)


def test_next_alpha_enforces_bounds_and_rejects_non_finite_parameters() -> None:
    alpha_high = next_alpha([False] * 500, 0.95)
    alpha_low = next_alpha([True] * 500, 0.95)
    assert ACI_MIN_ALPHA <= alpha_low <= ACI_MAX_ALPHA
    assert ACI_MIN_ALPHA <= alpha_high <= ACI_MAX_ALPHA

    for bad_level in (0.0, 1.0, 1.5, float("nan")):
        with pytest.raises(VarError):
            next_alpha([False, True], bad_level)

    for bad_gamma in (-0.1, 1.0, float("nan"), float("inf")):
        with pytest.raises(VarError):
            next_alpha([False, True], 0.95, gamma=bad_gamma)


def test_var_model_run_records_produce_valid_bounded_json_without_nan() -> None:
    series = make_daily_series(count=760, seed=23)
    results = evaluate_series(series, models=lambda: [EwmaModel()], horizons=(1,))
    result, _, champion_path = results[0]
    assert result.champion == "ewma"
    assert isinstance(champion_path, ForecastPath)

    backtests = backtest_champion_var(series, champion_path)
    with pytest.raises(Exception):
        model_run_records(series, results, "abc1234", backtests, "")
    records = model_run_records(series, results, "abc1234", backtests, "fhs_aci_ewma")
    var_records = [record for record in records if record.task == "var"]
    assert len(var_records) == 2
    for record in var_records:
        params_json = json.dumps(record.params, sort_keys=True, allow_nan=False)
        metrics_json = json.dumps(record.metrics, sort_keys=True, allow_nan=False)
        assert len(params_json.encode("utf-8")) < MAX_PARAMS_BYTES
        assert len(metrics_json.encode("utf-8")) < MAX_METRICS_BYTES
        assert len(record.data_snapshot) == 32
        assert record.model == "fhs_aci_ewma"
        assert record.horizon_days == 1
