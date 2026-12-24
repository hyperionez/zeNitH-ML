import math
import sys
import types

import numpy as np
import pytest
from scipy import stats

from fm_eval import FmEvalError
from fm_eval.adapters import (
    KRONOS_CLIP,
    KRONOS_NORMALIZATION_EPSILON,
    Chronos3Adapter,
    KronosAdapter,
    SeriesInput,
    Toto2Adapter,
    optional_import,
)
from fm_eval.registry import MODEL_REGISTRY
from fm_eval.transforms import (
    EPSILON,
    STEPS,
    TEST_DAYS,
    backtest_direct_quantile_var,
    direct_var_es,
    duan_smearing_variances,
    ensemble_path,
    horizon_paths,
    kronos_path_variances,
    pad_left_with_mask,
    quantile_integral_variance,
    quantile_variance_trapezoid,
    sorted_quantiles,
)
from ml_worker.risk.var import ACI_GAMMA, ACI_MAX_ALPHA, ACI_MIN_ALPHA, next_alpha


def chronos_quantile_grid() -> np.ndarray:
    interior = np.round(np.linspace(0.01, 0.99, 99), 6)
    return np.concatenate([[0.001, 0.005], interior, [0.995, 0.999]])


def test_duan_smearing_causal_boundary_step_seven():
    total = 500
    origins = np.arange(100, total)
    rng = np.random.default_rng(7)
    log_targets = -7.0 + rng.normal(0.0, 0.3, size=total)
    predictions = np.full((len(origins), STEPS), -7.1, dtype=float)
    probe = 420
    probe_row = probe - int(origins[0])

    baseline = duan_smearing_variances(log_targets, origins, predictions)

    mutated_future = log_targets.copy()
    mutated_future[probe:] += 2.5
    after_future = duan_smearing_variances(mutated_future, origins, predictions)
    assert np.array_equal(
        baseline.variances[probe_row], after_future.variances[probe_row]
    )
    assert np.array_equal(baseline.failed[probe_row], after_future.failed[probe_row])

    mutated_last_observed = log_targets.copy()
    mutated_last_observed[probe - 1] += 2.5
    after_boundary = duan_smearing_variances(
        mutated_last_observed, origins, predictions
    )
    for step_index in range(STEPS):
        assert (
            after_boundary.variances[probe_row, step_index]
            != baseline.variances[probe_row, step_index]
        )

    mutated_after_k7_origin = predictions.copy()
    mutated_after_k7_origin[probe_row - 6, 6] += 2.0
    after_non_causal_origin = duan_smearing_variances(
        log_targets, origins, mutated_after_k7_origin
    )
    assert (
        after_non_causal_origin.variances[probe_row, 6]
        == baseline.variances[probe_row, 6]
    )

    mutated_exact_k7_origin = predictions.copy()
    mutated_exact_k7_origin[probe_row - 7, 6] += 2.0
    after_causal_origin = duan_smearing_variances(
        log_targets, origins, mutated_exact_k7_origin
    )
    assert (
        after_causal_origin.variances[probe_row, 6] != baseline.variances[probe_row, 6]
    )


def test_duan_smearing_lognormal_clip_fallback_and_validation():
    rng = np.random.default_rng(42)
    sigma = 0.6
    total = 450
    origins = np.arange(50, total)
    log_targets = -6.0 + rng.normal(0.0, sigma, size=total)
    predictions = np.full((len(origins), STEPS), -6.0, dtype=float)

    result = duan_smearing_variances(log_targets, origins, predictions)
    inferred_factor = result.variances[-1, 0] / math.exp(-6.0)
    expected_factor = math.exp(0.5 * sigma * sigma)
    assert inferred_factor == pytest.approx(expected_factor, rel=0.12)

    assert result.variances[10, 0] == pytest.approx(
        max(math.exp(-6.0) - EPSILON, EPSILON), rel=1e-12
    )

    huge_targets = np.full(total, 100.0, dtype=float)
    clipped = duan_smearing_variances(huge_targets, origins, predictions, clip=4.0)
    expected_clipped = math.exp(-6.0) * math.exp(4.0) - EPSILON
    assert np.isfinite(clipped.variances[-1, 0])
    assert clipped.variances[-1, 0] == pytest.approx(expected_clipped, rel=1e-12)

    overflow_predictions = predictions.copy()
    overflow_predictions[-1, 0] = 750.0
    overflow_predictions[-1, 1] = float("nan")
    overflowed = duan_smearing_variances(log_targets, origins, overflow_predictions)
    assert bool(overflowed.failed[-1, 0]) is True
    assert bool(overflowed.failed[-1, 1]) is True
    assert np.isnan(overflowed.variances[-1, 0])

    empty = duan_smearing_variances(
        log_targets, np.array([], dtype=np.int64), np.empty((0, STEPS))
    )
    assert len(empty.origins) == 0

    with pytest.raises(ValueError):
        duan_smearing_variances(log_targets, np.array([10, 12]), np.zeros((2, STEPS)))
    with pytest.raises(ValueError):
        duan_smearing_variances(log_targets, origins, np.zeros((len(origins), 3)))


def test_pad_left_with_mask_short_long_and_empty():
    short = np.array([2.5, 3.0, 4.0])
    padded, mask = pad_left_with_mask(short, 6)
    assert np.array_equal(padded, np.array([2.5, 2.5, 2.5, 2.5, 3.0, 4.0]))
    assert np.array_equal(mask, np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]))

    long_values = np.arange(10, dtype=float)
    trimmed, full_mask = pad_left_with_mask(long_values, 4)
    assert np.array_equal(trimmed, np.array([6.0, 7.0, 8.0, 9.0]))
    assert np.array_equal(full_mask, np.ones(4, dtype=float))

    with pytest.raises(ValueError):
        pad_left_with_mask(np.array([]), 512)


def test_horizon_paths_exact_origins_and_failure_counting():
    total_days = 740
    origins = np.arange(total_days - 371, total_days)
    variances = np.full((len(origins), STEPS), 0.002, dtype=float)
    failed = np.zeros((len(origins), STEPS), dtype=bool)

    one_day, seven_day = horizon_paths(origins, variances, failed, total_days)
    assert len(one_day.origins) == TEST_DAYS
    assert int(one_day.origins[0]) == total_days - 365
    assert int(one_day.origins[-1]) == total_days - 1
    assert one_day.failed == 0
    assert np.allclose(one_day.forecasts, 0.002)

    assert len(seven_day.origins) == TEST_DAYS
    assert int(seven_day.origins[0]) == total_days - 371
    assert int(seven_day.origins[-1]) == total_days - 7
    assert seven_day.failed == 0
    assert np.allclose(seven_day.forecasts, 0.002 * STEPS)

    failed[10, 0] = True
    variances[15, 3] = float("nan")
    variances[20, :] = 0.0
    dropped_origins = np.delete(origins, -1)
    dropped_variances = np.delete(variances, -1, axis=0)
    dropped_failed = np.delete(failed, -1, axis=0)

    one_broken, seven_broken = horizon_paths(
        dropped_origins, dropped_variances, dropped_failed, total_days
    )
    assert one_broken.failed == 3
    assert len(one_broken.origins) == TEST_DAYS - 3
    assert seven_broken.failed == 3
    assert len(seven_broken.origins) == TEST_DAYS - 3


def test_kronos_path_variances_threshold_ohlc_validation_and_formulas():
    last_close = 100.0
    valid_path = np.zeros((STEPS, 6), dtype=float)
    for step in range(STEPS):
        close = last_close * (1.02 ** (step + 1))
        valid_path[step] = [
            close * 0.99,
            close * 1.03,
            close * 0.97,
            close,
            10.0,
            1000.0,
        ]

    paths = np.repeat(valid_path[None, :, :], 30, axis=0)
    exact = kronos_path_variances(paths, last_close)
    assert exact.failed is False
    assert exact.valid_paths == 30
    expected_return_var = math.log(1.02) ** 2
    expected_parkinson = (math.log(1.03 / 0.97) ** 2) / (4.0 * math.log(2.0))
    assert np.allclose(exact.path_return, expected_return_var, rtol=1e-12)
    assert np.allclose(exact.parkinson, expected_parkinson, rtol=1e-12)

    six_invalid = paths.copy()
    six_invalid[0, 2, 1] = six_invalid[0, 2, 2] - 1.0
    six_invalid[1, 0, 3] = 0.0
    six_invalid[2, 1, 3] = -5.0
    six_invalid[3, 4, 2] = 0.0
    six_invalid[4, 5, 1] = float("nan")
    six_invalid[5, 6, 0] = float("inf")
    boundary_pass = kronos_path_variances(six_invalid, last_close)
    assert boundary_pass.valid_paths == 24
    assert boundary_pass.failed is False

    seven_invalid = six_invalid.copy()
    seven_invalid[6, 3, 1] = seven_invalid[6, 3, 2] - 0.01
    boundary_fail = kronos_path_variances(seven_invalid, last_close)
    assert boundary_fail.valid_paths == 23
    assert boundary_fail.failed is True
    assert np.isnan(boundary_fail.path_return).all()
    assert np.isnan(boundary_fail.parkinson).all()

    bad_close = kronos_path_variances(paths, 0.0)
    assert bad_close.failed is True

    with pytest.raises(ValueError):
        kronos_path_variances(np.zeros((5, 3, 4)), last_close)


def test_quantile_variance_trapezoid_normal_and_crossing_rearrangement():
    grid = chronos_quantile_grid()
    sigma = 0.035
    normal_quantiles = stats.norm.ppf(grid, loc=0.002, scale=sigma)
    shuffled = normal_quantiles.copy()
    shuffled[10], shuffled[50] = shuffled[50], shuffled[10]
    shuffled[80], shuffled[90] = shuffled[90], shuffled[80]

    assert np.all(np.diff(sorted_quantiles(shuffled)) >= 0.0)
    variances, failed = quantile_variance_trapezoid(
        grid, np.vstack([normal_quantiles, shuffled])
    )
    assert failed is False
    assert variances[0] == variances[1]
    assert variances[0] == pytest.approx(sigma * sigma, rel=0.025)

    broken_quantiles = normal_quantiles.copy()
    broken_quantiles[5] = float("nan")
    nan_variances, nan_failed = quantile_variance_trapezoid(grid, broken_quantiles)
    assert nan_failed is True
    assert np.isnan(nan_variances).all()

    wrong_len, wrong_failed = quantile_variance_trapezoid(grid[:-1], normal_quantiles)
    assert wrong_failed is True
    assert np.isnan(wrong_len).all()


def test_quantile_integral_variance_lognormal():
    grid = chronos_quantile_grid()
    mu = -7.0
    sigma = 0.5
    log_quantiles = stats.norm.ppf(grid, loc=mu, scale=sigma)
    result = quantile_integral_variance(grid, log_quantiles)
    assert result.shape == (1,)
    assert np.isfinite(result[0])
    assert result[0] == pytest.approx(math.exp(mu + 0.5 * sigma * sigma), rel=0.05)


def test_direct_quantile_var_es_invariants_and_aci_parity():
    grid = chronos_quantile_grid()
    rng = np.random.default_rng(99)
    total = 120
    returns = rng.normal(0.0, 0.03, size=total)
    origins = np.arange(20, total)
    step_one = np.tile(stats.norm.ppf(grid, loc=0.0, scale=0.03), (len(origins), 1))
    step_one[:, [2, 3]] = step_one[:, [3, 2]]

    for level in (0.95, 0.99):
        backtest = backtest_direct_quantile_var(
            returns, origins, grid, step_one, level, gamma=ACI_GAMMA
        )
        assert np.all(np.isfinite(backtest.value_at_risk))
        assert np.all(np.isfinite(backtest.expected_shortfall))
        assert np.all(backtest.value_at_risk > 0.0)
        assert np.all(backtest.value_at_risk <= backtest.expected_shortfall)

        target = 1.0 - level
        expected_alpha = target
        for index, violated in enumerate(backtest.violations):
            assert backtest.alphas[index] == pytest.approx(expected_alpha, abs=1e-15)
            expected_alpha = min(
                max(
                    expected_alpha + ACI_GAMMA * (target - float(violated)),
                    ACI_MIN_ALPHA,
                ),
                ACI_MAX_ALPHA,
            )
        assert expected_alpha == pytest.approx(
            next_alpha(backtest.violations, level, ACI_GAMMA), abs=1e-15
        )

    positive_quantiles = np.linspace(0.01, 0.10, len(grid))
    var_pos, es_pos = direct_var_es(grid, positive_quantiles, 0.05)
    assert var_pos > 0.0
    assert var_pos <= es_pos


def test_ensemble_path_averages_and_fails_when_component_fails():
    expected = [10, 11, 12, 13, 14]
    first = (np.array([10, 11, 13, 14]), np.array([0.002, 0.004, float("nan"), 0.006]))
    second = (np.array([10, 12, 13, 14]), np.array([0.006, 0.002, 0.004, 0.0]))
    combined = ensemble_path(1, first, second, expected)
    assert combined.horizon == 1
    assert np.array_equal(combined.origins, np.array([10]))
    assert combined.forecasts[0] == pytest.approx(0.004, rel=1e-12)
    assert combined.failed == 4


def test_chronos3_adapter_passes_cross_learning_false(monkeypatch):
    import torch

    recorded_calls: list[dict[str, object]] = []
    grid = chronos_quantile_grid().tolist()

    class FakePipeline:
        quantiles = grid

        def predict_quantiles(self, payload, **kwargs):
            recorded_calls.append({"payload": payload, "kwargs": dict(kwargs)})
            outputs = [
                torch.full(
                    (1, kwargs["prediction_length"], len(grid)),
                    -6.5,
                    dtype=torch.float32,
                )
                for _ in payload
            ]
            return outputs, None

    class FakeBaseChronosPipeline:
        @classmethod
        def from_pretrained(cls, repo, **kwargs):
            recorded_calls.append({"from_pretrained": repo, "kwargs": dict(kwargs)})
            return FakePipeline()

    fake_module = types.ModuleType("chronos")
    fake_module.BaseChronosPipeline = FakeBaseChronosPipeline
    monkeypatch.setitem(sys.modules, "chronos", fake_module)

    tiny_spec = MODEL_REGISTRY["chronos3_tiny_zs"]
    adapter = Chronos3Adapter(tiny_spec, threads=1, offline=True)
    log_pred = adapter.predict_log_rv([SeriesInput(np.linspace(-7.0, -6.0, 64))])
    assert log_pred.medians.shape == (1, STEPS)
    assert recorded_calls[0]["kwargs"]["revision"] == tiny_spec.hf_revision
    assert recorded_calls[0]["kwargs"]["local_files_only"] is True
    assert recorded_calls[1]["kwargs"]["cross_learning"] is False
    assert recorded_calls[1]["kwargs"]["prediction_length"] == STEPS
    assert recorded_calls[1]["kwargs"]["batch_size"] == tiny_spec.batch_size
    adapter.close()

    cov_spec = MODEL_REGISTRY["chronos3_mini_cov_zs"]
    cov_adapter = Chronos3Adapter(cov_spec, threads=1, offline=True)
    cov_input = SeriesInput(
        np.linspace(-7.0, -6.0, 64),
        np.linspace(-0.01, 0.01, 64),
        np.linspace(-7.5, -6.5, 64),
    )
    cov_adapter.predict_log_rv([cov_input])
    cov_call = recorded_calls[-1]
    assert cov_call["kwargs"]["cross_learning"] is False
    assert isinstance(cov_call["payload"][0], dict)
    assert set(cov_call["payload"][0]["past_covariates"]) == {
        "log_return",
        "log_range_rv",
    }
    cov_adapter.close()

    ret_spec = MODEL_REGISTRY["chronos3_mini_ret_zs"]
    ret_adapter = Chronos3Adapter(ret_spec, threads=1, offline=True)
    ret_pred = ret_adapter.predict_return_quantiles([SeriesInput(np.zeros(64))])
    assert ret_pred.quantiles.shape == (1, STEPS, len(grid))
    assert recorded_calls[-1]["kwargs"]["cross_learning"] is False
    ret_adapter.close()


def test_kronos_adapter_micro_batches_independent_paths():
    import torch

    recorded_batches: list[tuple[int, int]] = []

    def fake_inference(
        tokenizer,
        model,
        inputs,
        past,
        future,
        context_length,
        pred_len,
        clip,
        temperature,
        top_k,
        top_p,
        sample_count,
        verbose,
    ):
        batch = int(inputs.shape[0])
        recorded_batches.append((batch, sample_count))
        assert clip == KRONOS_CLIP
        assert pred_len == STEPS
        noise = torch.randn(batch, pred_len, 6, dtype=torch.float32) * 0.05
        return noise.numpy()

    adapter = object.__new__(KronosAdapter)
    adapter.spec = MODEL_REGISTRY["kronos_small_zs"]
    adapter.torch = torch
    adapter.device = "cpu"
    adapter.tokenizer = None
    adapter.model = None
    adapter.inference = fake_inference

    window = np.tile(np.array([100.0, 102.0, 98.0, 101.0, 50.0, 5000.0]), (64, 1))
    window[:, 3] += np.linspace(0.0, 5.0, 64)
    history = np.zeros((64, 5), dtype=np.float32)
    future = np.zeros((STEPS, 5), dtype=np.float32)

    first = adapter.sample_paths(window, history, future, samples=25, seed=12345)
    second = adapter.sample_paths(window, history, future, samples=25, seed=12345)
    assert recorded_batches[:3] == [(10, 1), (10, 1), (5, 1)]
    assert first.paths.shape == (25, STEPS, 6)
    assert np.array_equal(first.paths, second.paths)
    assert not np.allclose(first.paths[0], first.paths[1])
    means = window.astype(np.float32).mean(axis=0)
    scale = window.astype(np.float32).std(axis=0) + KRONOS_NORMALIZATION_EPSILON
    assert np.all(np.abs(first.paths - means) < 5.0 * scale)


def test_optional_import_converts_import_error_to_fm_eval_error(monkeypatch):
    with pytest.raises(FmEvalError, match="optional dependency"):
        optional_import("nonexistent_fm_optional_pkg_xyz", "test_owner")

    monkeypatch.setitem(sys.modules, "toto2", None)
    with pytest.raises(FmEvalError, match="toto2"):
        Toto2Adapter(MODEL_REGISTRY["toto2_22m_zs"], threads=1, offline=True)
