import csv
import io
import json
import math
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest
from scipy import stats

from fm_eval import FmEvalError
from fm_eval import __main__ as cli
from fm_eval import adapters as adapters_module
from fm_eval import benchmark as benchmark_module
from fm_eval import runner as runner_module
from fm_eval.adapters import (
    LogRvPrediction,
    PathPrediction,
    QuantilePrediction,
    SeriesInput,
)
from fm_eval.benchmark import (
    KRONOS_SAMPLES_HIGH,
    KRONOS_SAMPLES_LOW,
    kronos_plan,
    read_kronos_plan,
)
from fm_eval.data import (
    CORE_MIN_DAYS,
    ChampionRecord,
    HourlyOhlcvBar,
    build_dataset,
    daily_ohlcva,
    is_core,
    load_snapshot,
    save_snapshot,
    write_json,
)
from fm_eval.registry import MODEL_REGISTRY, select_models
from fm_eval.report import json_ready
from fm_eval.runner import RunOptions, classical_arrays, run_walk_forward
from fm_eval.scoring import score_experiment
from fm_eval.transforms import STEPS
from ml_worker.risk.evaluate import backtest_champion_var, evaluate_series
from ml_worker.risk.series import HourlyClose, daily_series
from tests.test_fm_eval_prefix_invariance import (
    chronos_quantile_grid,
    make_synthetic_dataset,
)


def make_fast_dataset(
    asset: str, length: int = 740, end_day: date = date(2026, 12, 19), seed: int = 13
):
    return make_synthetic_dataset(length=length, seed=seed, asset=asset)


def make_hourly_bars(
    start_day: date, num_days: int, seed: int = 5, base_price: float = 100.0
) -> list[HourlyOhlcvBar]:
    rng = np.random.default_rng(seed)
    bars: list[HourlyOhlcvBar] = []
    price = base_price
    for day_offset in range(num_days):
        day = start_day + timedelta(days=day_offset)
        day_start = datetime(day.year, day.month, day.day, 0, 0, tzinfo=UTC)
        for hour in range(24):
            open_price = price
            step_return = float(rng.normal(0.0, 0.006))
            close_price = max(open_price * math.exp(step_return), 1.0)
            span = 0.004 * abs(step_return) + 0.002
            high = max(open_price, close_price) * (1.0 + span)
            low = min(open_price, close_price) * max(0.5, 1.0 - span)
            volume = 25.0 + float(rng.random()) * 10.0
            stamp = day_start + timedelta(hours=hour)
            bars.append(
                HourlyOhlcvBar(stamp, open_price, high, low, close_price, volume)
            )
            price = close_price
    return bars


def _fake_classical_arrays(dataset) -> dict[str, np.ndarray]:
    total = len(dataset.series)
    origins_h1 = np.arange(total - 365, total, dtype=np.int64)
    origins_h7 = np.arange(total - 371, total - 6, dtype=np.int64)
    rv = dataset.series.realized_variance
    arrays: dict[str, np.ndarray] = {
        "champion_h1": np.array("ewma"),
        "champion_h7": np.array("ewma"),
        "models": np.array(["ewma", "garch11_t", "har_rv", "lightgbm_har"]),
    }
    scales = {"ewma": 1.4, "garch11_t": 1.6, "har_rv": 1.5, "lightgbm_har": 1.7}
    for name, scale in scales.items():
        arrays[f"{name}_h1_origins"] = origins_h1
        arrays[f"{name}_h1_forecasts"] = np.maximum(rv[origins_h1 - 1] * scale, 1e-6)
        arrays[f"{name}_h1_failed"] = np.array(0, dtype=np.int64)
        arrays[f"{name}_h7_origins"] = origins_h7
        arrays[f"{name}_h7_forecasts"] = np.maximum(
            rv[origins_h7 - 1] * 7.0 * scale, 1e-6
        )
        arrays[f"{name}_h7_failed"] = np.array(0, dtype=np.int64)
    for level, mult in ((95, 1.65), (99, 2.33)):
        var_est = np.sqrt(arrays["ewma_h1_forecasts"]) * mult
        es_est = var_est * 1.25
        violations = dataset.series.returns[origins_h1] < -var_est
        arrays[f"fhs{level}_origins"] = origins_h1
        arrays[f"fhs{level}_var"] = var_est
        arrays[f"fhs{level}_es"] = es_est
        arrays[f"fhs{level}_violations"] = violations
    return arrays


class RecordingAdapter:
    def __init__(self, spec, calls: list[tuple[str, str]]) -> None:
        self.spec = spec
        self.calls = calls
        self.closed = False
        self.grid = chronos_quantile_grid()
        self.z_scores = stats.norm.ppf(self.grid)

    def predict_log_rv(self, inputs: list[SeriesInput]) -> LogRvPrediction:
        self.calls.append((self.spec.name, "predict_log_rv"))
        medians = np.array(
            [[float(np.mean(item.target[-10:]))] * STEPS for item in inputs],
            dtype=float,
        )
        if self.spec.quantile_diagnostic:
            quantiles = medians[:, :, None] + 0.2 * self.z_scores[None, None, :]
            return LogRvPrediction(medians, self.grid, quantiles)
        return LogRvPrediction(medians)

    def predict_return_quantiles(self, inputs: list[SeriesInput]) -> QuantilePrediction:
        self.calls.append((self.spec.name, "predict_return_quantiles"))
        quantiles = np.empty((len(inputs), STEPS, len(self.grid)), dtype=float)
        for row, item in enumerate(inputs):
            sigma = max(float(np.std(item.target[-30:])), 0.01)
            quantiles[row] = sigma * self.z_scores[None, :]
        return QuantilePrediction(self.grid, quantiles)

    def sample_paths(
        self, window, history_stamps, future_stamps, samples, seed
    ) -> PathPrediction:
        self.calls.append((self.spec.name, "sample_paths"))
        last_close = float(window[-1, 3])
        paths = np.empty((samples, STEPS, 6), dtype=float)
        rng = np.random.default_rng(seed)
        for sample in range(samples):
            price = last_close
            for step in range(STEPS):
                next_price = max(price * math.exp(float(rng.normal(0.0, 0.02))), 1e-3)
                paths[sample, step] = [
                    price,
                    max(price, next_price) * 1.01,
                    min(price, next_price) * 0.99,
                    next_price,
                    10.0,
                    1000.0,
                ]
                price = next_price
        return PathPrediction(paths)

    def close(self) -> None:
        self.closed = True


def test_daily_ohlcva_alignment_and_snapshot_roundtrip(tmp_path):
    bars = make_hourly_bars(date(2026, 1, 1), num_days=5, seed=9)
    closes = [HourlyClose(bar.hour_start, bar.close, bar.high, bar.low) for bar in bars]
    series = daily_series("BTC", closes)
    ohlcva = daily_ohlcva(series, bars)

    assert ohlcva.days == series.days
    assert ohlcva.values.shape == (len(series.days), 6)
    day_one = series.days[0]
    day_bars = [bar for bar in bars if bar.hour_start.astimezone(UTC).date() == day_one]
    open_price, high_price = day_bars[0].open, max(bar.high for bar in day_bars)
    low_price, close_price = min(bar.low for bar in day_bars), day_bars[-1].close
    volume = sum(bar.volume for bar in day_bars)
    amount = volume * ((open_price + high_price + low_price + close_price) / 4.0)
    expected_bar = [open_price, high_price, low_price, close_price, volume, amount]
    assert ohlcva.values[0] == pytest.approx(expected_bar, rel=1e-12)

    bad_bars = list(bars)
    bad_bars[24] = replace(bad_bars[24], volume=-10000.0)
    with pytest.raises(FmEvalError):
        daily_ohlcva(series, bad_bars)

    zero_open_bars = list(bars)
    zero_open_bars[24] = replace(zero_open_bars[24], open=0.0)
    with pytest.raises(FmEvalError):
        daily_ohlcva(series, zero_open_bars)

    dataset = build_dataset("BTC", bars, end_day=date(2026, 1, 4))
    assert dataset.series.days[-1] == date(2026, 1, 4)
    assert is_core(dataset) is False

    snapshot_dir = tmp_path / "snapshot"
    champions = [ChampionRecord("BTC", 1, "ewma", "2026-12-19T00:00:00+00:00")]
    save_snapshot(
        snapshot_dir,
        [dataset],
        date(2026, 1, 4),
        champions,
        {"SHORT": "5 complete days"},
    )
    meta, loaded = load_snapshot(snapshot_dir)
    assert meta["end_day"] == "2026-01-04"
    assert meta["excluded_assets"] == {"SHORT": "5 complete days"}
    restored = loaded["BTC"]
    assert restored.series.days == dataset.series.days
    assert np.array_equal(restored.series.returns, dataset.series.returns)
    assert np.array_equal(
        restored.series.realized_variance, dataset.series.realized_variance
    )
    assert np.array_equal(restored.series.range_variance, dataset.series.range_variance)
    assert np.array_equal(restored.ohlcva.values, dataset.ohlcva.values)
    assert restored.data_snapshot == dataset.data_snapshot
    assert isinstance(meta["assets"][0].get("ohlcva_sha256"), str)

    legacy_meta = json.loads((snapshot_dir / "meta.json").read_text(encoding="utf-8"))
    legacy_meta["assets"][0].pop("ohlcva_sha256")
    write_json(snapshot_dir / "meta.json", legacy_meta)
    _, legacy_loaded = load_snapshot(snapshot_dir)
    assert np.array_equal(legacy_loaded["BTC"].ohlcva.values, dataset.ohlcva.values)


def test_core_asset_selection_requires_exact_end_day_and_736_days(
    tmp_path, monkeypatch
):
    end_day = date(2026, 12, 19)
    btc_bars = make_hourly_bars(
        end_day - timedelta(days=CORE_MIN_DAYS), CORE_MIN_DAYS + 1, seed=1
    )
    short_bars = make_hourly_bars(end_day - timedelta(days=100), 101, seed=2)
    stale_bars = make_hourly_bars(
        end_day - timedelta(days=CORE_MIN_DAYS + 5), CORE_MIN_DAYS + 1, seed=3
    )

    class FakeReadOnlyStore:
        @classmethod
        def connect(cls, conninfo: str):
            return cls()

        def close(self) -> None:
            return None

        def forecast_assets(self) -> list[str]:
            return ["BTC", "SHORT", "STALE"]

        def active_champions(self) -> list[ChampionRecord]:
            return []

        def hourly_bars(self, asset: str) -> list[HourlyOhlcvBar]:
            return {"BTC": btc_bars, "SHORT": short_bars, "STALE": stale_bars}[asset]

    from fm_eval import data as data_module

    monkeypatch.setattr(data_module, "ReadOnlyMarketStore", FakeReadOnlyStore)
    snapshot_dir = tmp_path / "snap"
    exit_code = cli.main(
        ["snapshot", "--out", str(snapshot_dir), "--end-day", end_day.isoformat()]
    )
    assert exit_code == cli.EXIT_OK
    meta, loaded = load_snapshot(snapshot_dir)
    assert list(loaded) == ["BTC"]
    assert len(loaded["BTC"].series) == CORE_MIN_DAYS
    assert loaded["BTC"].series.days[-1] == end_day
    assert "SHORT" in meta["excluded_assets"]
    assert "STALE" in meta["excluded_assets"]


def _kronos_entry(seconds_per_batch: float, coins: int = 4) -> dict[str, object]:
    return {
        "kronos_small_zs": {
            "status": "ok",
            "origins_total": 371 * coins,
            "seconds_per_micro_batch": seconds_per_batch,
        }
    }


def _adapter_loader(calls: list[tuple[str, str]]):
    return lambda spec, threads, offline, device: RecordingAdapter(spec, calls)


def test_kronos_plan_rules_read_plan_and_asset_override(tmp_path, monkeypatch):
    datasets = {
        asset: make_fast_dataset(asset, seed=index + 1)
        for index, asset in enumerate(["ALGO", "BTC", "FIL", "SUI"])
    }
    assert kronos_plan({}, datasets)["samples"] == KRONOS_SAMPLES_LOW
    assert kronos_plan({}, datasets)["kronos_small_assets"] is None

    fast_plan = kronos_plan(_kronos_entry(0.1), datasets)
    assert fast_plan["samples"] == KRONOS_SAMPLES_HIGH
    assert fast_plan["kronos_small_assets"] is None

    medium_plan = kronos_plan(_kronos_entry(1.0), datasets)
    assert medium_plan["samples"] == KRONOS_SAMPLES_LOW
    assert medium_plan["kronos_small_assets"] is None

    q4_plan = kronos_plan(_kronos_entry(5.0), datasets)
    assert q4_plan["samples"] == KRONOS_SAMPLES_LOW
    assert q4_plan["kronos_small_assets"] == ["BTC", "SUI", "ALGO"]

    bench_path = tmp_path / "benchmark_7d0.json"
    assert read_kronos_plan(bench_path) == {}
    write_json(bench_path, {"kronos_plan": q4_plan})
    assert read_kronos_plan(bench_path) == q4_plan

    monkeypatch.setattr(runner_module, "classical_arrays", _fake_classical_arrays)
    calls: list[tuple[str, str]] = []
    loader = _adapter_loader(calls)
    kronos_spec = MODEL_REGISTRY["kronos_small_zs"]
    status_q4 = run_walk_forward(
        datasets,
        tmp_path,
        RunOptions(models=[kronos_spec], kronos_samples=2, adapter_loader=loader),
    )
    assert set(status_q4["kronos_small_zs"]) == {"ALGO", "BTC", "SUI"}
    assert "FIL" not in status_q4["kronos_small_zs"]

    status_override = run_walk_forward(
        datasets,
        tmp_path,
        RunOptions(
            models=[kronos_spec],
            kronos_samples=2,
            assets=["FIL"],
            resume=True,
            adapter_loader=loader,
        ),
    )
    assert status_override["kronos_small_zs"]["FIL"]["status"] == "completed"


def test_kronos_plan_zero_seconds_does_not_trigger_q4():
    datasets = {"BTC": make_fast_dataset("BTC", seed=19)}
    zero_plan = kronos_plan(_kronos_entry(0.0, coins=1), datasets)
    assert zero_plan["samples"] == KRONOS_SAMPLES_HIGH
    assert zero_plan["kronos_small_assets"] is None


def test_runner_resume_skips_completed_and_time_budget_triggers_resource_limit(
    tmp_path, monkeypatch
):
    datasets = {
        "BTC": make_fast_dataset("BTC", seed=21),
        "ETH": make_fast_dataset("ETH", seed=22),
    }
    monkeypatch.setattr(runner_module, "classical_arrays", _fake_classical_arrays)
    calls: list[tuple[str, str]] = []
    loader = _adapter_loader(calls)
    spec = MODEL_REGISTRY["ttm_r2_zs"]

    first_status = run_walk_forward(
        {"BTC": datasets["BTC"]},
        tmp_path,
        RunOptions(models=[spec], adapter_loader=loader),
    )
    assert first_status[spec.name]["BTC"]["status"] == "completed"
    calls_after_first = len(calls)
    assert calls_after_first > 0

    second_status = run_walk_forward(
        {"BTC": datasets["BTC"]},
        tmp_path,
        RunOptions(models=[spec], resume=True, adapter_loader=loader),
    )
    assert second_status[spec.name]["BTC"]["status"] == "completed"
    assert len(calls) == calls_after_first

    third_status = run_walk_forward(
        datasets,
        tmp_path,
        RunOptions(models=[spec], resume=True, adapter_loader=loader),
    )
    assert third_status[spec.name]["ETH"]["status"] == "completed"
    assert len(calls) == 2 * calls_after_first

    clock_values = [0.0, 0.0, 0.0, 0.0, 100.0, 100.0, 100.0]

    def fake_clock() -> float:
        return clock_values.pop(0) if len(clock_values) > 1 else clock_values[0]

    created_adapters: list[RecordingAdapter] = []

    def tracking_loader(model_spec, threads, offline, device):
        adapter = RecordingAdapter(model_spec, calls)
        created_adapters.append(adapter)
        return adapter

    monkeypatch.setattr(runner_module.time, "perf_counter", fake_clock)
    budget_status = run_walk_forward(
        {"BTC": datasets["BTC"]},
        tmp_path / "budget",
        RunOptions(
            models=[MODEL_REGISTRY["chronos3_tiny_zs"]],
            time_budget_minutes=1,
            adapter_loader=tracking_loader,
        ),
    )
    assert budget_status["chronos3_tiny_zs"]["BTC"]["status"] == "failed"
    assert "time budget" in str(budget_status["chronos3_tiny_zs"]["BTC"]["reason"])
    assert created_adapters and created_adapters[-1].closed is True


def test_classical_arrays_parity_with_evaluate_series():
    dataset = make_fast_dataset("BTC", length=740, seed=37)
    arrays = classical_arrays(dataset)
    evaluated = evaluate_series(dataset.series, chronos_loader=None)

    for result, _, champion_path in evaluated:
        horizon = result.horizon
        assert str(arrays[f"champion_h{horizon}"]) == result.champion
        prefix = f"{result.champion}_h{horizon}"
        assert np.array_equal(arrays[f"{prefix}_origins"], champion_path.origins)
        assert np.allclose(
            arrays[f"{prefix}_forecasts"],
            champion_path.forecasts,
            rtol=1e-12,
            atol=1e-15,
        )
        assert int(arrays[f"{prefix}_failed"]) == champion_path.failed
        if horizon == 1:
            for backtest in backtest_champion_var(dataset.series, champion_path):
                tag = f"fhs{round(backtest.level * 100)}"
                var_exp = np.array([item.value_at_risk for item in backtest.estimates])
                es_exp = np.array(
                    [item.expected_shortfall for item in backtest.estimates]
                )
                assert np.allclose(
                    arrays[f"{tag}_var"], var_exp, rtol=1e-12, atol=1e-15
                )
                assert np.allclose(arrays[f"{tag}_es"], es_exp, rtol=1e-12, atol=1e-15)
                assert np.array_equal(arrays[f"{tag}_violations"], backtest.violations)


def test_registry_scoring_reports_and_cli_exit_codes(tmp_path, monkeypatch):
    tier_one = [spec.name for spec in select_models("1", None)]
    assert "ttm_r2_zs" in tier_one and "kronos_small_zs" in tier_one
    assert "toto2_22m_zs" not in tier_one
    all_models = [spec.name for spec in select_models("all", None)]
    assert "toto2_22m_zs" in all_models and "chronos3_mini_cov_zs" in all_models
    assert "chronos2_zs" not in all_models and "timesfm25_zs" not in all_models
    assert [
        spec.name for spec in select_models("1", ["chronos3_tiny_zs", "ttm_r2_zs"])
    ] == ["ttm_r2_zs", "chronos3_tiny_zs"]
    with pytest.raises(FmEvalError):
        select_models("1", ["does_not_exist"])
    with pytest.raises(FmEvalError):
        select_models("99", None)

    datasets = {
        "BTC": make_fast_dataset("BTC", seed=51),
        "SUI": make_fast_dataset("SUI", seed=52),
    }
    snap = tmp_path / "snapshot"
    save_snapshot(
        snap,
        list(datasets.values()),
        date(2026, 12, 19),
        [ChampionRecord("BTC", 1, "har_rv", "2026-12-19T00:00:00+00:00")],
        {},
    )
    run_dir = tmp_path / "run"
    monkeypatch.setattr(runner_module, "classical_arrays", _fake_classical_arrays)
    calls: list[tuple[str, str]] = []
    chosen = select_models(
        "1", ["ttm_r2_zs", "ens_har_ttm_r2", "chronos3_mini_zs", "chronos3_mini_ret_zs"]
    )
    run_walk_forward(
        datasets,
        run_dir,
        RunOptions(models=chosen, adapter_loader=_adapter_loader(calls)),
    )
    ok_bench = {
        "status": "ok",
        "inference_25_seconds": 1.0,
        "delta_rss_bytes": 100_000_000,
    }
    write_json(
        run_dir / "benchmark_7d0.json",
        {
            "threads": 4,
            "kronos_samples_measured": 30,
            "models": {
                spec.name: ok_bench for spec in chosen if spec.name != "ens_har_ttm_r2"
            },
            "kronos_plan": {},
        },
    )

    assert cli.main(["score", "--snapshot", str(snap), "--run", str(run_dir)]) == 0
    assert cli.main(["report", "--run", str(run_dir)]) == cli.EXIT_OK
    for filename in (
        "scores_coin.json",
        "scores_var.json",
        "scores_panel.json",
        "manifest.json",
    ):
        text = (run_dir / filename).read_text(encoding="utf-8")
        assert "NaN" not in text and "Infinity" not in text
        json.loads(text)

    panel = json.loads((run_dir / "scores_panel.json").read_text(encoding="utf-8"))
    assert any("differs from recomputed" in warning for warning in panel["warnings"])
    coin_csv = (run_dir / "scores_coin.csv").read_text(encoding="utf-8")
    var_csv = (run_dir / "scores_var.csv").read_text(encoding="utf-8")
    coin_rows = list(csv.DictReader(io.StringIO(coin_csv)))
    var_rows = list(csv.DictReader(io.StringIO(var_csv)))
    assert len(coin_rows) > 0
    assert any(row["var_model"] == "q_aci_chronos3_mini_zs" for row in var_rows)
    assert any(row.get("diagnostic_qint_qlike") for row in coin_rows)
    report_text = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "## 7d.0 Benchmark CPU" in report_text
    assert "## 7d.1 Verdict" in report_text and "## VaR/ES" in report_text

    ready = json_ready(
        {
            "nan": float("nan"),
            "inf": float("inf"),
            "flag": np.bool_(True),
            "int": np.int64(7),
        }
    )
    assert ready == {"nan": None, "inf": None, "flag": True, "int": 7}

    base_args = ["run", "--snapshot", str(snap), "--out", str(run_dir)]
    assert (
        cli.main([*base_args, "--time-budget-minutes", "0"]) == cli.EXIT_CONFIGURATION
    )
    assert cli.main([*base_args, "--kronos-samples", "0"]) == cli.EXIT_CONFIGURATION
    assert (
        cli.main(
            ["run", "--snapshot", str(tmp_path / "missing"), "--out", str(run_dir)]
        )
        == cli.EXIT_CONFIGURATION
    )

    scores_direct = score_experiment(
        datasets, run_dir, select_models("1", ["ttm_r2_zs", "kronos_small_zs"]), None
    )
    kronos_h1 = [
        row
        for row in scores_direct["coin"]
        if row["model"] == "kronos_small_zs" and row["horizon"] == 1
    ]
    assert len(kronos_h1) == 2
    assert all(
        row["disqualified"] is True and row["holm_p"] == 1.0 for row in kronos_h1
    )

    def failing_ttm(spec, threads, offline):
        raise FmEvalError("offline fail")

    monkeypatch.setattr(adapters_module, "TtmR2Adapter", failing_ttm)
    partial_args = ["run", "--snapshot", str(snap), "--out", str(tmp_path / "partial")]
    assert cli.main([*partial_args, "--models", "ttm_r2_zs"]) == cli.EXIT_PARTIAL

    monkeypatch.setattr(
        adapters_module,
        "TtmR2Adapter",
        lambda spec, threads, offline: RecordingAdapter(spec, calls),
    )
    ok_args = ["run", "--snapshot", str(snap), "--out", str(tmp_path / "ok_run")]
    assert cli.main([*ok_args, "--models", "ttm_r2_zs"]) == cli.EXIT_OK

    monkeypatch.setattr(
        benchmark_module,
        "_spawn",
        lambda snapshot, spec, threads, samples, offline: {
            "model": spec.name,
            "status": "failed",
            "reason": "simulated failure",
        },
    )
    bench_args = [
        "benchmark",
        "--snapshot",
        str(snap),
        "--out",
        str(tmp_path / "bench"),
    ]
    assert cli.main([*bench_args, "--models", "ttm_r2_zs"]) == cli.EXIT_PARTIAL
