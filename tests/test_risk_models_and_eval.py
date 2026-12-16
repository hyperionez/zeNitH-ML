import json
import math
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from unittest.mock import patch

import numpy as np
import pytest
from scipy import stats

from ml_worker.risk import evaluate as evaluate_cli
from ml_worker.risk.evaluate import (
    DEFAULT_GIT_COMMIT,
    evaluate_series,
    git_commit,
    model_run_records,
)
from ml_worker.risk.evaluation import (
    HORIZONS,
    EvaluationError,
    ForecastPath,
    ModelScore,
    diebold_mariano,
    mincer_zarnowitz,
    qlike_losses,
    required_days,
    score_paths,
    walk_forward,
)
from ml_worker.risk.models import (
    EWMA_LAMBDA,
    EWMA_WARMUP_DAYS,
    GARCH_REFIT_EVERY,
    BoostingModel,
    EwmaModel,
    GarchModel,
    HarModel,
    ModelError,
    direct_targets,
    har_features,
)
from ml_worker.risk.series import (
    MIN_HISTORY_DAYS,
    VARIANCE_FLOOR,
    DailySeries,
    HourlyClose,
    daily_series,
)
from ml_worker.risk.store import HistoryStoreError, PostgresHistoryStore


def synthetic_series(
    length: int,
    seed: int = 123,
    asset: str = "BTC",
) -> DailySeries:
    rng = np.random.default_rng(seed)
    days = tuple(date(2023, 1, 1) + timedelta(days=offset) for offset in range(length))
    variance = np.empty(length, dtype=float)
    returns = np.empty(length, dtype=float)
    sigma2 = 0.0009
    for idx in range(length):
        shock = rng.standard_t(df=6) / math.sqrt(6 / 4)
        ret = math.sqrt(sigma2) * shock
        returns[idx] = ret
        variance[idx] = max(sigma2 * (0.7 + 0.6 * rng.random()), VARIANCE_FLOOR)
        sigma2 = 0.00005 + 0.08 * ret * ret + 0.87 * sigma2
    range_var = np.maximum(variance * (0.8 + 0.4 * rng.random(length)), VARIANCE_FLOOR)
    return DailySeries(asset, days, returns, variance, range_var)


def make_full_day_bars(day: date, closes: list[float]) -> list[HourlyClose]:
    start = datetime(day.year, day.month, day.day, 0, 0, tzinfo=UTC)
    return [
        HourlyClose(
            start + timedelta(hours=hour),
            close=close,
            high=close * 1.01,
            low=close * 0.99,
        )
        for hour, close in enumerate(closes)
    ]


def test_daily_series_computes_exact_rv_range_and_skips_gaps_and_incomplete_days():
    day0 = date(2026, 1, 1)
    day1 = date(2026, 1, 2)
    day2 = date(2026, 1, 3)
    day3 = date(2026, 1, 4)
    day5 = date(2026, 1, 6)

    bars = (
        make_full_day_bars(day0, [100.0] * 24)
        + make_full_day_bars(day1, [100.0 * (1.005 ** (hour + 1)) for hour in range(24)])
        + make_full_day_bars(day2, [110.0] * 23)
        + make_full_day_bars(day3, [110.0] * 24)
        + make_full_day_bars(day5, [115.0] * 24)
    )
    series = daily_series("BTC", bars)

    assert series.days == (day1,)
    expected_hourly = math.log(1.005)
    assert series.returns[0] == pytest.approx(24.0 * expected_hourly, rel=1e-12)
    assert series.realized_variance[0] == pytest.approx(
        24.0 * expected_hourly * expected_hourly, rel=1e-12
    )
    expected_range = 24.0 * (math.log(1.01 / 0.99) ** 2) / (4.0 * math.log(2.0))
    assert series.range_variance[0] == pytest.approx(expected_range, rel=1e-12)


def test_daily_series_skips_day_with_duplicate_hour_missing_another_hour():
    day0 = date(2026, 1, 1)
    day1 = date(2026, 1, 2)
    start1 = datetime(2026, 1, 2, 0, 0, tzinfo=UTC)
    bars_day1_dup = [
        HourlyClose(start1, close=101.0, high=102.0, low=100.0),
        HourlyClose(start1, close=101.0, high=102.0, low=100.0),
    ] + [
        HourlyClose(
            start1 + timedelta(hours=hour),
            close=101.0 + hour * 0.1,
            high=102.0 + hour * 0.1,
            low=100.0 + hour * 0.1,
        )
        for hour in range(1, 23)
    ]
    assert len(bars_day1_dup) == 24

    series = daily_series("BTC", make_full_day_bars(day0, [100.0] * 24) + bars_day1_dup)
    assert series.days == ()

    non_zero_minute = make_full_day_bars(day1, [101.0] * 24)
    non_zero_minute[5] = HourlyClose(
        datetime(2026, 1, 2, 5, 30, tzinfo=UTC), close=101.0, high=102.0, low=100.0
    )
    assert daily_series("BTC", make_full_day_bars(day0, [100.0] * 24) + non_zero_minute).days == ()

    bad_ohlc = make_full_day_bars(day1, [101.0] * 24)
    bad_ohlc[3] = HourlyClose(
        datetime(2026, 1, 2, 3, 0, tzinfo=UTC), close=99.0, high=102.0, low=100.0
    )
    assert daily_series("BTC", make_full_day_bars(day0, [100.0] * 24) + bad_ohlc).days == ()


def test_daily_series_snapshot_hash_reflects_range_variance_and_dates():
    base = synthetic_series(20, seed=51)
    altered_range = DailySeries(
        base.asset,
        base.days,
        base.returns.copy(),
        base.realized_variance.copy(),
        base.range_variance * 2.0,
    )
    assert base.snapshot_hash() != altered_range.snapshot_hash()

    shifted_middle = list(base.days)
    shifted_middle[5] = shifted_middle[5] + timedelta(days=1)
    altered_dates = DailySeries(
        base.asset,
        tuple(shifted_middle),
        base.returns.copy(),
        base.realized_variance.copy(),
        base.range_variance.copy(),
    )
    assert base.snapshot_hash() != altered_dates.snapshot_hash()


def test_ewma_model_matches_exact_recursion_and_checks_warmup():
    series = synthetic_series(60, seed=11)
    model = EwmaModel()

    with pytest.raises(ModelError):
        model.forecast(series.head(EWMA_WARMUP_DAYS), horizon=1)

    manual = float(np.mean(series.returns[:EWMA_WARMUP_DAYS] ** 2))
    for ret in series.returns[EWMA_WARMUP_DAYS:]:
        manual = EWMA_LAMBDA * manual + (1.0 - EWMA_LAMBDA) * ret * ret
    assert model.forecast(series, horizon=1) == pytest.approx(manual, rel=1e-12)
    assert model.forecast(series, horizon=7) == pytest.approx(7.0 * manual, rel=1e-12)

    zero_series = DailySeries(
        "BTC",
        series.days,
        np.zeros(len(series)),
        np.full(len(series), VARIANCE_FLOOR),
        np.full(len(series), VARIANCE_FLOOR),
    )
    assert model.forecast(zero_series, horizon=1) == VARIANCE_FLOOR


def test_direct_targets_and_har_model_recover_known_coefficients():
    rv = np.arange(1.0, 21.0)
    days = tuple(date(2025, 1, 1) + timedelta(days=idx) for idx in range(20))
    tiny = DailySeries("BTC", days, np.zeros(20), rv, rv)

    targets_h1 = direct_targets(tiny, horizon=1)
    assert np.isnan(targets_h1[-1])
    assert targets_h1[0] == pytest.approx(2.0)
    assert targets_h1[18] == pytest.approx(20.0)

    targets_h7 = direct_targets(tiny, horizon=7)
    assert np.all(np.isnan(targets_h7[-7:]))
    assert targets_h7[0] == pytest.approx(sum(range(2, 9)))
    assert targets_h7[12] == pytest.approx(sum(range(14, 21)))

    rng = np.random.default_rng(7)
    length = 400
    days_long = tuple(date(2024, 1, 1) + timedelta(days=idx) for idx in range(length))
    realized = np.empty(length, dtype=float)
    realized[:30] = 0.001 + 0.0005 * rng.random(30)
    c0, c1, c2, c3 = 0.0002, 0.35, 0.30, 0.20
    for idx in range(29, length - 1):
        day_rv = realized[idx]
        week_rv = float(np.mean(realized[idx - 6 : idx + 1]))
        month_rv = float(np.mean(realized[idx - 29 : idx + 1]))
        realized[idx + 1] = c0 + c1 * day_rv + c2 * week_rv + c3 * month_rv
    clean = DailySeries("BTC", days_long, np.zeros(length), realized, realized)

    har = HarModel()
    with pytest.raises(ModelError):
        har.forecast(clean.head(200), horizon=1)

    latest = har_features(clean)[-1]
    expected_next = c0 + c1 * latest[0] + c2 * latest[1] + c3 * latest[2]
    assert har.forecast(clean, horizon=1) == pytest.approx(expected_next, rel=1e-9)


def test_garch_model_converges_and_reuses_params_between_refits():
    series = synthetic_series(400, seed=42)
    model = GarchModel()

    with pytest.raises(ModelError):
        model.forecast(series.head(249), horizon=1)

    first = model.forecast(series.head(350), horizon=1)
    assert math.isfinite(first) and first >= VARIANCE_FLOOR
    fitted_params = model._params.copy()

    second = model.forecast(series.head(350 + GARCH_REFIT_EVERY - 1), horizon=7)
    assert math.isfinite(second) and second >= VARIANCE_FLOOR
    assert np.array_equal(model._params, fitted_params)

    third = model.forecast(series.head(350 + GARCH_REFIT_EVERY), horizon=1)
    assert math.isfinite(third) and third >= VARIANCE_FLOOR

    shorter_pred = model.forecast(series.head(300), horizon=1)
    assert math.isfinite(shorter_pred) and shorter_pred >= VARIANCE_FLOOR
    assert model._fitted_at == 300


def test_boosting_model_predicts_without_future_leakage():
    series = synthetic_series(650, seed=99)
    with pytest.raises(ModelError):
        BoostingModel().forecast(series.head(400), horizon=1)

    origin = 600
    clean_model = BoostingModel()
    pred_clean = clean_model.forecast(series.head(origin), horizon=7)
    assert math.isfinite(pred_clean) and pred_clean >= VARIANCE_FLOOR

    mutated_rv = series.realized_variance.copy()
    mutated_rv[origin:] = 999.0
    mutated_ret = series.returns.copy()
    mutated_ret[origin:] = 5.0
    mutated = DailySeries(
        series.asset,
        series.days,
        mutated_ret,
        mutated_rv,
        series.range_variance.copy(),
    )
    pred_mutated = BoostingModel().forecast(mutated.head(origin), horizon=7)
    assert pred_mutated == pred_clean

    reused_shorter = clean_model.forecast(series.head(580), horizon=7)
    assert math.isfinite(reused_shorter) and reused_shorter >= VARIANCE_FLOOR
    assert clean_model._fitted_at == 580


def test_qlike_mincer_zarnowitz_and_diebold_mariano():
    realized = np.array([1.0, 2.0, 3.0, 4.0])
    assert np.allclose(qlike_losses(realized, realized), 0.0)
    assert np.all(qlike_losses(realized, realized * 1.5) > 0.0)
    assert np.all(qlike_losses(realized, realized * 0.5) > 0.0)

    alpha, beta, r2 = mincer_zarnowitz(realized, realized)
    assert alpha == pytest.approx(0.0, abs=1e-12)
    assert beta == pytest.approx(1.0, abs=1e-12)
    assert r2 == pytest.approx(1.0, abs=1e-12)

    transformed = 0.25 + 1.5 * realized
    alpha2, beta2, r2_2 = mincer_zarnowitz(transformed, realized)
    assert alpha2 == pytest.approx(0.25, abs=1e-12)
    assert beta2 == pytest.approx(1.5, abs=1e-12)
    assert r2_2 == pytest.approx(1.0, abs=1e-12)

    _, _, const_r2 = mincer_zarnowitz(np.ones(4), realized)
    assert const_r2 == 0.0

    rng = np.random.default_rng(17)
    baseline = 1.0 + 0.1 * rng.standard_normal(120)
    better = baseline - 0.15 + 0.05 * rng.standard_normal(120)

    stat_h1, p_h1 = diebold_mariano(better, baseline, horizon=1)
    expected_t = stats.ttest_1samp(better - baseline, 0.0)
    assert stat_h1 == pytest.approx(expected_t.statistic, rel=1e-12)
    assert p_h1 == pytest.approx(expected_t.pvalue, rel=1e-12)
    assert stat_h1 < 0.0 and p_h1 < 0.05

    stat_h7, p_h7 = diebold_mariano(better, baseline, horizon=7)
    assert stat_h7 < 0.0 and p_h7 < 0.05

    assert diebold_mariano(baseline, baseline, horizon=1) == (0.0, 1.0)
    assert diebold_mariano(baseline, baseline, horizon=7) == (0.0, 1.0)
    assert diebold_mariano(better[:10], baseline[:9], horizon=1) == (0.0, 1.0)
    assert diebold_mariano(better[:10], baseline[:10], horizon=0) == (0.0, 1.0)
    assert diebold_mariano(better[:7], baseline[:7], horizon=7) == (0.0, 1.0)
    assert diebold_mariano(np.array([float("nan"), 1.0, 2.0]), np.array([1.0, 1.0, 1.0]), 1) == (
        0.0,
        1.0,
    )


def test_walk_forward_never_sees_future_data_and_counts_failures():
    series = synthetic_series(750, seed=21)
    seen_lengths: list[int] = []

    @dataclass
    class SpyModel:
        name: str = "spy"
        complexity: int = 0
        fail_origin: int = -1

        def params(self) -> dict[str, object]:
            return {"kind": "spy"}

        def forecast(self, history: DailySeries, horizon: int) -> float:
            seen_lengths.append(len(history))
            if len(history) == self.fail_origin:
                raise ModelError("simulated failure")
            return float(history.realized_variance[-1]) * horizon

    spy = SpyModel(fail_origin=400)
    path = walk_forward(spy, series, horizon=7, test_days=365)
    assert path.failed == 1
    assert len(path.forecasts) == 364
    assert seen_lengths[0] == 750 - 365 - 7 + 1
    assert seen_lengths[-1] == 750 - 7
    assert 400 not in path.origins

    mutated_rv = series.realized_variance.copy()
    mutated_rv[-1] = 100.0
    mutated = DailySeries(
        series.asset, series.days, series.returns, mutated_rv, series.range_variance
    )
    path_before_last = walk_forward(SpyModel(), series, horizon=1, test_days=365)
    path_mutated = walk_forward(SpyModel(), mutated, horizon=1, test_days=365)
    assert np.array_equal(path_before_last.forecasts[:-1], path_mutated.forecasts[:-1])

    with pytest.raises(EvaluationError):
        walk_forward(SpyModel(), series.head(400), horizon=1, test_days=365)


def test_score_paths_enforces_complexity_order_dm_significance_and_failure_cap():
    origins = np.arange(365, 365 + 200)
    realized = np.full(200, 1.0)
    rng = np.random.default_rng(5)

    ewma_fc = np.full(200, 2.5)
    garch_fc = 2.499 + 0.05 * rng.standard_normal(200)
    har_fc = np.full(200, 1.05) + 0.01 * rng.standard_normal(200)
    broken_lgb_fc = np.full(180, 1.0)

    paths = [
        ForecastPath("lightgbm_har", 3, 1, origins[:180], broken_lgb_fc, realized[:180], failed=20),
        ForecastPath("har_rv", 2, 1, origins, har_fc, realized, failed=10),
        ForecastPath("garch11_t", 1, 1, origins, garch_fc, realized, failed=0),
        ForecastPath("ewma", 0, 1, origins, ewma_fc, realized, failed=0),
    ]
    result = score_paths(paths)
    assert [score.model for score in result.scores] == ["ewma", "garch11_t", "har_rv"]
    assert result.champion == "har_rv"
    assert result.scores[0].dm_p_value is None
    assert result.scores[1].compared_with == "ewma"
    assert result.scores[2].compared_with == "ewma"
    assert result.scores[2].dm_p_value is not None and result.scores[2].dm_p_value < 0.05

    no_sig_result = score_paths([paths[2], paths[3]])
    assert no_sig_result.champion == "ewma"

    all_failed = [
        ForecastPath("ewma", 0, 1, origins[:180], ewma_fc[:180], realized[:180], failed=20)
    ]
    with pytest.raises(EvaluationError):
        score_paths(all_failed)

    nan_score = ModelScore(
        model="ewma",
        complexity=0,
        horizon=1,
        days=10,
        qlike=float("nan"),
        mse=float("inf"),
        mz_alpha=0.0,
        mz_beta=1.0,
        mz_r2=float("-inf"),
        failed=0,
        dm_statistic=float("nan"),
        dm_p_value=None,
        compared_with=None,
    )
    encoded = json.dumps(nan_score.metrics(), allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["qlike"] is None
    assert decoded["mse"] is None
    assert decoded["mz_r2"] is None
    assert decoded["dm_statistic"] is None


def test_evaluate_series_enforces_required_days_for_default_horizons():
    @dataclass
    class FastModel:
        name: str
        complexity: int
        scale: float

        def params(self) -> dict[str, object]:
            return {"scale": self.scale}

        def forecast(self, history: DailySeries, horizon: int) -> float:
            return float(np.mean(history.realized_variance[-30:])) * horizon * self.scale

    needed = required_days(HORIZONS)
    assert needed == MIN_HISTORY_DAYS + max(HORIZONS) - 1
    assert needed == 736

    one_short = synthetic_series(needed - 1, seed=33)
    with pytest.raises(EvaluationError, match=f"need {needed}"):
        evaluate_series(
            one_short,
            models=lambda: [FastModel("ewma", 0, 1.5), FastModel("har_rv", 2, 1.0)],
            horizons=HORIZONS,
        )

    exact_needed = synthetic_series(needed, seed=33)
    results = evaluate_series(
        exact_needed,
        models=lambda: [FastModel("ewma", 0, 1.5), FastModel("har_rv", 2, 1.0)],
        horizons=HORIZONS,
    )
    assert [result.horizon for result, _, _ in results] == list(HORIZONS)
    assert all(
        path.model == result.champion and path.horizon == result.horizon
        for result, _, path in results
    )


def test_evaluate_series_model_run_records_git_commit_and_cli_exit_codes():
    @dataclass
    class FastModel:
        name: str
        complexity: int
        scale: float

        def params(self) -> dict[str, object]:
            return {"scale": self.scale}

        def forecast(self, history: DailySeries, horizon: int) -> float:
            return float(np.mean(history.realized_variance[-30:])) * horizon * self.scale

    needed = required_days(HORIZONS)
    too_short = synthetic_series(needed - 1, seed=3)
    with pytest.raises(EvaluationError, match=f"need {needed}"):
        evaluate_series(too_short, models=lambda: [FastModel("ewma", 0, 1.0)])

    long_series = synthetic_series(needed + 10, seed=34)
    results = evaluate_series(
        long_series,
        models=lambda: [FastModel("ewma", 0, 1.8), FastModel("har_rv", 2, 1.0)],
        horizons=HORIZONS,
    )
    records = model_run_records(long_series, results, commit="abc1234")
    assert len(records) == 4
    assert sum(1 for record in records if record.champion) == 2
    for record in records:
        assert len(record.data_snapshot) == 32
        assert record.git_commit == "abc1234"
        assert record.metrics["first_day"] == long_series.days[0].isoformat()
        assert record.metrics["last_day"] == long_series.days[-1].isoformat()
        json.dumps(record.metrics, allow_nan=False)
        json.dumps(record.params, allow_nan=False)

    assert git_commit({"ML_GIT_COMMIT": "v0.12.0-abc123"}) == "v0.12.0-abc123"
    assert git_commit({"ML_GIT_COMMIT": "invalid commit!"}) == DEFAULT_GIT_COMMIT
    assert git_commit({}) == DEFAULT_GIT_COMMIT

    assert evaluate_cli.main(["--asset", "USDT"]) == evaluate_cli.EXIT_ABORTED

    with patch.object(
        PostgresHistoryStore,
        "connect",
        side_effect=HistoryStoreError("db down"),
    ):
        assert evaluate_cli.main(["--asset", "BTC"]) == evaluate_cli.EXIT_ABORTED

    class FakeEvalStore:
        def __init__(self) -> None:
            self.closed = False
            self.saved = []

        def hourly_closes(self, asset: str):
            return []

        def insert_model_runs(self, runs):
            self.saved.extend(runs)

        def close(self) -> None:
            self.closed = True

    fail_store = FakeEvalStore()
    with patch.object(PostgresHistoryStore, "connect", return_value=fail_store):
        assert evaluate_cli.main(["--asset", "BTC"]) == evaluate_cli.EXIT_ASSET_FAILED
    assert fail_store.closed is True

    ok_store = FakeEvalStore()
    with (
        patch.object(PostgresHistoryStore, "connect", return_value=ok_store),
        patch.object(evaluate_cli, "daily_series", return_value=long_series),
        patch.object(evaluate_cli, "evaluate_series", return_value=results),
    ):
        assert evaluate_cli.main(["--asset", "BTC"]) == evaluate_cli.EXIT_OK
    assert len(ok_store.saved) == 6
    var_records = [record for record in ok_store.saved if record.task == evaluate_cli.VAR_TASK]
    vol_records = [record for record in ok_store.saved if record.task == evaluate_cli.TASK]
    assert len(var_records) == 2
    assert len(vol_records) == 4
    one_day_champion = next(
        path.model for result, _, path in results if result.horizon == evaluate_cli.VAR_HORIZON
    )
    assert all(record.model == f"fhs_aci_{one_day_champion}" for record in var_records)
    assert all(record.champion is True for record in var_records)
    assert ok_store.closed is True
