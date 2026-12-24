import math
from datetime import date, timedelta

import numpy as np
from scipy import stats

from fm_eval.adapters import (
    LogRvPrediction,
    PathPrediction,
    QuantilePrediction,
    SeriesInput,
)
from fm_eval.data import AssetDataset, DailyOhlcv
from fm_eval.registry import MODEL_REGISTRY
from fm_eval.runner import run_log_rv, run_ohlcv_paths, run_return_quantiles
from fm_eval.transforms import STEPS
from ml_worker.risk.series import VARIANCE_FLOOR, DailySeries


def chronos_quantile_grid() -> np.ndarray:
    interior = np.round(np.linspace(0.01, 0.99, 99), 6)
    return np.concatenate([[0.001, 0.005], interior, [0.995, 0.999]])


def make_synthetic_dataset(
    length: int = 742, seed: int = 101, asset: str = "BTC"
) -> AssetDataset:
    rng = np.random.default_rng(seed)
    end_day = date(2026, 12, 19)
    days = tuple(
        end_day - timedelta(days=length - 1 - index) for index in range(length)
    )
    returns = np.empty(length, dtype=float)
    realized = np.empty(length, dtype=float)
    range_var = np.empty(length, dtype=float)
    ohlcva = np.empty((length, 6), dtype=float)
    price = 100.0
    sigma2 = 0.0009
    for index in range(length):
        shock = rng.standard_t(df=6) / math.sqrt(6.0 / 4.0)
        ret = math.sqrt(sigma2) * shock
        next_price = max(price * math.exp(ret), 1.0)
        high = max(price, next_price) * (1.0 + 0.01 * abs(shock) + 0.005)
        low = min(price, next_price) * max(0.5, 1.0 - 0.01 * abs(shock) - 0.005)
        volume = 1000.0 + 100.0 * rng.random()
        amount = volume * ((price + high + low + next_price) / 4.0)
        returns[index] = ret
        realized[index] = max(sigma2 * (0.7 + 0.6 * rng.random()), VARIANCE_FLOOR)
        range_var[index] = max(
            realized[index] * (0.85 + 0.3 * rng.random()), VARIANCE_FLOOR
        )
        ohlcva[index] = [price, high, low, next_price, volume, amount]
        price = next_price
        sigma2 = 0.00005 + 0.08 * ret * ret + 0.87 * sigma2
    series = DailySeries(asset, days, returns, realized, range_var)
    return AssetDataset(
        asset, series, DailyOhlcv(days, ohlcva), series.snapshot_hash().hex()
    )


def mutate_future(
    dataset: AssetDataset, start_origin: int, factor: float = 1000.0
) -> AssetDataset:
    returns = dataset.series.returns.copy()
    realized = dataset.series.realized_variance.copy()
    range_var = dataset.series.range_variance.copy()
    ohlcva = dataset.ohlcva.values.copy()
    returns[start_origin:] = returns[start_origin:] * factor + 0.25
    realized[start_origin:] = realized[start_origin:] * factor
    range_var[start_origin:] = range_var[start_origin:] * factor
    ohlcva[start_origin:, :4] = ohlcva[start_origin:, :4] * factor
    ohlcva[start_origin:, 4:] = ohlcva[start_origin:, 4:] * factor
    series = DailySeries(
        dataset.asset, dataset.series.days, returns, realized, range_var
    )
    return AssetDataset(
        dataset.asset,
        series,
        DailyOhlcv(dataset.series.days, ohlcva),
        series.snapshot_hash().hex(),
    )


class FakeLogRvAdapter:
    def __init__(self, spec, with_quantiles: bool = False) -> None:
        self.spec = spec
        self.with_quantiles = with_quantiles
        self.grid = chronos_quantile_grid()
        self.z_scores = stats.norm.ppf(self.grid)

    def predict_log_rv(self, inputs: list[SeriesInput]) -> LogRvPrediction:
        medians = np.empty((len(inputs), STEPS), dtype=float)
        quantiles = (
            np.empty((len(inputs), STEPS, len(self.grid)), dtype=float)
            if self.with_quantiles
            else None
        )
        for row, item in enumerate(inputs):
            base = float(np.mean(item.target[-10:]))
            if item.log_return is not None and item.log_range_variance is not None:
                base += 0.05 * float(np.mean(item.log_return[-5:])) + 0.02 * float(
                    np.mean(item.log_range_variance[-5:])
                )
            for step in range(STEPS):
                value = base + 0.01 * step
                medians[row, step] = value
                if quantiles is not None:
                    quantiles[row, step] = value + 0.25 * self.z_scores
        return LogRvPrediction(
            medians, self.grid if self.with_quantiles else None, quantiles
        )

    def close(self) -> None:
        return None


class FakeReturnQuantileAdapter:
    def __init__(self, spec) -> None:
        self.spec = spec
        self.grid = chronos_quantile_grid()
        self.z_scores = stats.norm.ppf(self.grid)

    def predict_return_quantiles(self, inputs: list[SeriesInput]) -> QuantilePrediction:
        quantiles = np.empty((len(inputs), STEPS, len(self.grid)), dtype=float)
        for row, item in enumerate(inputs):
            recent = item.target[-30:]
            mu = float(np.mean(recent)) * 0.1
            sigma = max(float(np.std(recent)), 0.01)
            for step in range(STEPS):
                quantiles[row, step] = mu + sigma * (1.0 + 0.02 * step) * self.z_scores
        return QuantilePrediction(self.grid, quantiles)

    def close(self) -> None:
        return None


class FakeKronosAdapter:
    def __init__(self, spec) -> None:
        self.spec = spec
        self.seen_windows: dict[int, np.ndarray] = {}

    def sample_paths(
        self, window, history_stamps, future_stamps, samples, seed
    ) -> PathPrediction:
        rng = np.random.default_rng(seed)
        last_close = float(window[-1, 3])
        mean_close = float(np.mean(window[:, 3]))
        scale = max(float(np.std(window[:, 3])) / max(mean_close, 1.0), 0.01)
        paths = np.empty((samples, STEPS, 6), dtype=float)
        for sample in range(samples):
            price = last_close
            for step in range(STEPS):
                ret = float(rng.normal(0.0, scale))
                next_close = max(price * math.exp(ret), 1e-3)
                high = max(price, next_close) * 1.01
                low = min(price, next_close) * 0.99
                volume = 500.0
                paths[sample, step] = [
                    price,
                    high,
                    low,
                    next_close,
                    volume,
                    volume * next_close,
                ]
                price = next_close
        return PathPrediction(paths)

    def close(self) -> None:
        return None


def _value_at(origins: np.ndarray, values: np.ndarray, target_origin: int) -> float:
    matches = np.where(origins == target_origin)[0]
    assert len(matches) == 1
    return float(values[matches[0]])


def test_prefix_invariance_pathway_a_duan_boundary_and_fhs_aci():
    dataset = make_synthetic_dataset(length=742, seed=201)
    probe_origins = (
        len(dataset.series) - 365,
        len(dataset.series) - 180,
        len(dataset.series) - 7,
    )

    for model_name, with_quantiles in (
        ("chronos3_mini_zs", True),
        ("chronos3_mini_cov_zs", False),
    ):
        spec = MODEL_REGISTRY[model_name]
        base = run_log_rv(
            FakeLogRvAdapter(spec, with_quantiles=with_quantiles), spec, dataset
        )

        for probe in probe_origins:
            mutated = mutate_future(dataset, probe, factor=1000.0)
            after = run_log_rv(
                FakeLogRvAdapter(spec, with_quantiles=with_quantiles), spec, mutated
            )

            base_pos = int(np.where(base["sweep_origins"] == probe)[0][0])
            after_pos = int(np.where(after["sweep_origins"] == probe)[0][0])
            assert np.array_equal(
                base["log_predictions"][base_pos], after["log_predictions"][after_pos]
            )
            assert np.array_equal(
                base["step_variances"][base_pos], after["step_variances"][after_pos]
            )
            assert _value_at(
                base["h1_origins"], base["h1_forecasts"], probe
            ) == _value_at(after["h1_origins"], after["h1_forecasts"], probe)
            assert _value_at(
                base["h7_origins"], base["h7_forecasts"], probe
            ) == _value_at(after["h7_origins"], after["h7_forecasts"], probe)
            for tag in ("fhs95", "fhs99"):
                assert _value_at(
                    base[f"{tag}_origins"], base[f"{tag}_var"], probe
                ) == _value_at(after[f"{tag}_origins"], after[f"{tag}_var"], probe)
                assert _value_at(
                    base[f"{tag}_origins"], base[f"{tag}_es"], probe
                ) == _value_at(after[f"{tag}_origins"], after[f"{tag}_es"], probe)
            if with_quantiles:
                assert _value_at(
                    base["qint_h1_origins"], base["qint_h1_forecasts"], probe
                ) == _value_at(
                    after["qint_h1_origins"], after["qint_h1_forecasts"], probe
                )
                assert _value_at(
                    base["qint_h7_origins"], base["qint_h7_forecasts"], probe
                ) == _value_at(
                    after["qint_h7_origins"], after["qint_h7_forecasts"], probe
                )

    spec = MODEL_REGISTRY["chronos3_tiny_zs"]
    probe = len(dataset.series) - 100
    base = run_log_rv(FakeLogRvAdapter(spec), spec, dataset)
    base_pos = int(np.where(base["sweep_origins"] == probe)[0][0])
    realized = dataset.series.realized_variance.copy()
    realized[probe - 1] *= 1000.0
    changed_prev = AssetDataset(
        dataset.asset,
        DailySeries(
            dataset.asset,
            dataset.series.days,
            dataset.series.returns,
            realized,
            dataset.series.range_variance,
        ),
        dataset.ohlcva,
        dataset.data_snapshot,
    )
    after_prev = run_log_rv(FakeLogRvAdapter(spec), spec, changed_prev)
    assert (
        after_prev["step_variances"][base_pos, 6] != base["step_variances"][base_pos, 6]
    )


def test_prefix_invariance_pathway_b1_kronos_and_fhs_aci():
    dataset = make_synthetic_dataset(length=742, seed=202)
    spec = MODEL_REGISTRY["kronos_small_zs"]
    probe = len(dataset.series) - 120

    base = run_ohlcv_paths(
        FakeKronosAdapter(spec), spec, dataset, samples=10, base_seed=20261220
    )
    mutated = mutate_future(dataset, probe, factor=1000.0)
    after = run_ohlcv_paths(
        FakeKronosAdapter(spec), spec, mutated, samples=10, base_seed=20261220
    )

    base_pos = int(np.where(base["sweep_origins"] == probe)[0][0])
    after_pos = int(np.where(after["sweep_origins"] == probe)[0][0])
    assert np.array_equal(
        base["step_variances"][base_pos], after["step_variances"][after_pos]
    )
    assert int(base["valid_paths"][base_pos]) == int(after["valid_paths"][after_pos])
    assert _value_at(base["h1_origins"], base["h1_forecasts"], probe) == _value_at(
        after["h1_origins"], after["h1_forecasts"], probe
    )
    assert _value_at(base["h7_origins"], base["h7_forecasts"], probe) == _value_at(
        after["h7_origins"], after["h7_forecasts"], probe
    )
    assert _value_at(
        base["park_h1_origins"], base["park_h1_forecasts"], probe
    ) == _value_at(after["park_h1_origins"], after["park_h1_forecasts"], probe)
    assert _value_at(
        base["park_h7_origins"], base["park_h7_forecasts"], probe
    ) == _value_at(after["park_h7_origins"], after["park_h7_forecasts"], probe)
    for tag in ("fhs95", "fhs99"):
        assert _value_at(
            base[f"{tag}_origins"], base[f"{tag}_var"], probe
        ) == _value_at(after[f"{tag}_origins"], after[f"{tag}_var"], probe)
        assert _value_at(base[f"{tag}_origins"], base[f"{tag}_es"], probe) == _value_at(
            after[f"{tag}_origins"], after[f"{tag}_es"], probe
        )


def test_prefix_invariance_pathway_b2_return_quantiles_direct_aci_and_fhs_aci():
    dataset = make_synthetic_dataset(length=742, seed=203)
    spec = MODEL_REGISTRY["chronos3_mini_ret_zs"]
    probe = len(dataset.series) - 90

    base = run_return_quantiles(FakeReturnQuantileAdapter(spec), spec, dataset)
    mutated = mutate_future(dataset, probe, factor=1000.0)
    after = run_return_quantiles(FakeReturnQuantileAdapter(spec), spec, mutated)

    base_pos = int(np.where(base["sweep_origins"] == probe)[0][0])
    after_pos = int(np.where(after["sweep_origins"] == probe)[0][0])
    assert np.array_equal(
        base["step_variances"][base_pos], after["step_variances"][after_pos]
    )
    assert _value_at(base["h1_origins"], base["h1_forecasts"], probe) == _value_at(
        after["h1_origins"], after["h1_forecasts"], probe
    )
    assert _value_at(base["h7_origins"], base["h7_forecasts"], probe) == _value_at(
        after["h7_origins"], after["h7_forecasts"], probe
    )
    for tag in ("fhs95", "fhs99", "q95", "q99"):
        assert _value_at(
            base[f"{tag}_origins"], base[f"{tag}_var"], probe
        ) == _value_at(after[f"{tag}_origins"], after[f"{tag}_var"], probe)
        assert _value_at(base[f"{tag}_origins"], base[f"{tag}_es"], probe) == _value_at(
            after[f"{tag}_origins"], after[f"{tag}_es"], probe
        )
    for tag in ("q95", "q99"):
        assert _value_at(
            base[f"{tag}_origins"], base[f"{tag}_alphas"], probe
        ) == _value_at(after[f"{tag}_origins"], after[f"{tag}_alphas"], probe)
