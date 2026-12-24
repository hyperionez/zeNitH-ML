import json
import math
import sys
import types
from dataclasses import dataclass
from datetime import date, timedelta
from unittest.mock import patch

import numpy as np
import pytest

from ml_worker.risk import evaluate as eval_mod
from ml_worker.risk import foundation as fnd
from ml_worker.risk.evaluation import (
    HORIZONS,
    TEST_DAYS,
    ConfidenceSet,
    EvaluationError,
    dm_hln_worse_p_value,
    model_confidence_set,
    required_days,
)
from ml_worker.risk.models import ModelError
from ml_worker.risk.series import VARIANCE_FLOOR, DailySeries
from ml_worker.risk.store import PostgresHistoryStore
from ml_worker.risk.var import CoverageTest, VarBacktest, VarError, VarEstimate


def make_series(
    length: int = 740, end_day: date = date(2026, 12, 15), seed: int = 101
) -> DailySeries:
    rng = np.random.default_rng(seed)
    start_day = end_day - timedelta(days=length - 1)
    days = tuple(start_day + timedelta(days=offset) for offset in range(length))
    variance = np.empty(length, dtype=float)
    returns = np.empty(length, dtype=float)
    sigma2 = 0.0008
    for index in range(length):
        ret = math.sqrt(sigma2) * rng.standard_normal()
        returns[index] = ret
        variance[index] = max(sigma2 * (0.8 + 0.4 * rng.random()), VARIANCE_FLOOR)
        sigma2 = 0.00004 + 0.08 * ret * ret + 0.86 * sigma2
    return DailySeries(
        "SYN", days, returns, variance, np.maximum(variance * 0.95, VARIANCE_FLOOR)
    )


@dataclass
class ScaledClassicalModel:
    name: str
    complexity: int
    scale: float

    def params(self) -> dict[str, object]:
        return {"scale": self.scale}

    def forecast(self, history: DailySeries, horizon: int) -> float:
        mean_rv = float(np.mean(history.realized_variance[-20:]))
        return max(mean_rv * horizon * self.scale, VARIANCE_FLOOR)


def pair_models(ewma_scale: float, har_scale: float):
    return lambda: [
        ScaledClassicalModel("ewma", 0, ewma_scale),
        ScaledClassicalModel("har_rv", 2, har_scale),
    ]


class ContextMeanPredictor:
    def __init__(self, shift: float = 0.0) -> None:
        self.shift = shift

    def predict_log_rv_medians(self, contexts):
        steps = np.arange(fnd.PREDICTION_STEPS, dtype=float) * 0.01
        rows = [
            float(np.mean(np.asarray(context[-14:], dtype=float))) + self.shift + steps
            for context in contexts
        ]
        return np.stack(rows) if rows else np.empty((0, fnd.PREDICTION_STEPS))

    close = staticmethod(lambda: None)


class OracleShiftPredictor:
    def __init__(
        self,
        series: DailySeries,
        noise_scale: float = 0.0,
        seed: int = 7,
        nan_origins: set[int] | None = None,
    ) -> None:
        self.targets = np.log(series.realized_variance + VARIANCE_FLOOR)
        self.total = len(series)
        self.noise_scale = noise_scale
        self.rng = np.random.default_rng(seed)
        self.nan_origins = set() if nan_origins is None else set(nan_origins)

    def predict_log_rv_medians(self, contexts):
        origins = np.arange(fnd.sweep_start(self.total), self.total + 1)
        indices = np.minimum(
            origins[:, None] + np.arange(fnd.PREDICTION_STEPS)[None, :], self.total - 1
        )
        rows = self.targets[indices].astype(float)
        if self.noise_scale > 0:
            rows = rows + self.rng.normal(0.0, self.noise_scale, size=rows.shape)
        if self.nan_origins:
            rows[np.isin(origins, list(self.nan_origins)), :] = float("nan")
        return rows

    close = staticmethod(lambda: None)


class FakeTensor:
    def __init__(self, array: np.ndarray) -> None:
        self._array = np.asarray(array, dtype=np.float32)

    double = lambda self: self
    numpy = lambda self: self._array.astype(np.float64)


def winner_loader(series: DailySeries):
    return lambda: OracleShiftPredictor(series, noise_scale=0.02)


def chronos_score(result):
    return next(item for item in result.scores if item.model == fnd.CHRONOS3_TINY_MODEL)


def sweep_contexts(targets: np.ndarray, origins: np.ndarray) -> list[np.ndarray]:
    return [
        targets[max(0, int(origin) - fnd.CONTEXT_LENGTH) : int(origin)]
        for origin in origins
    ]


def test_prefix_invariance_and_causal_boundary_for_walk_forward_and_duan_smearing():
    base = make_series(length=740, seed=11)
    cutoff = 620
    mut_rv = base.realized_variance.copy()
    mut_rv[cutoff:] = mut_rv[cutoff:] * 1000.0
    mutated = DailySeries(
        base.asset, base.days, base.returns.copy(), mut_rv, base.range_variance.copy()
    )

    sweep_base = fnd.chronos3_walk_forward(base, ContextMeanPredictor())
    sweep_mut = fnd.chronos3_walk_forward(mutated, ContextMeanPredictor())
    for horizon in HORIZONS:
        left, right = sweep_base.paths[horizon], sweep_mut.paths[horizon]
        mask = left.origins <= cutoff
        assert np.any(mask) and np.array_equal(left.origins[mask], right.origins[mask])
        assert np.array_equal(left.forecasts[mask], right.forecasts[mask])

    targets = np.log(base.realized_variance + VARIANCE_FLOOR)
    targets_mut = np.log(mut_rv + VARIANCE_FLOOR)
    origins = np.arange(fnd.sweep_start(len(base)), len(base) + 1)
    predictor = ContextMeanPredictor()
    preds = predictor.predict_log_rv_medians(sweep_contexts(targets, origins))
    preds_mut = predictor.predict_log_rv_medians(sweep_contexts(targets_mut, origins))

    var_base, fac_base, _ = fnd.duan_smearing(targets, origins, preds)
    var_mut, fac_mut, _ = fnd.duan_smearing(targets_mut, origins, preds_mut)
    row = int(np.where(origins == cutoff)[0][0])
    assert np.array_equal(fac_base[row], fac_mut[row])
    assert np.array_equal(var_base[row], var_mut[row])

    step_seven = fnd.PREDICTION_STEPS - 1
    target_k7 = targets.copy()
    target_k7[(cutoff - fnd.PREDICTION_STEPS) + step_seven] += 2.5
    assert (
        fnd.duan_smearing(target_k7, origins, preds)[1][row, step_seven]
        != fac_base[row, step_seven]
    )
    target_future = targets.copy()
    target_future[cutoff] += 2.5
    assert (
        fnd.duan_smearing(target_future, origins, preds)[1][row, step_seven]
        == fac_base[row, step_seven]
    )


def test_duan_smearing_live_factors_manual_match_min_count_and_clipping():
    series = make_series(length=740, seed=19)
    total = len(series)
    targets = np.log(series.realized_variance + VARIANCE_FLOOR)
    origins = np.arange(fnd.sweep_start(total), total + 1)
    preds = ContextMeanPredictor(shift=-0.25).predict_log_rv_medians(
        sweep_contexts(targets, origins)
    )
    _, factors, residuals = fnd.duan_smearing(targets, origins, preds)

    start = int(origins[0])
    for step in range(1, fnd.PREDICTION_STEPS + 1):
        low = max(start, total - step - fnd.SMEARING_WINDOW + 1)
        high = total - step
        manual = [
            targets[origin + step - 1] - preds[origin - start, step - 1]
            for origin in range(low, high + 1)
        ]
        clipped = np.clip(manual, -fnd.SMEARING_CLIP, fnd.SMEARING_CLIP)
        assert factors[-1, step - 1] == pytest.approx(
            float(np.mean(np.exp(clipped))), rel=1e-12
        )
        assert np.allclose(residuals[low - start : high - start + 1, step - 1], manual)

    sweep = fnd.chronos3_walk_forward(series, ContextMeanPredictor(shift=-0.25))
    assert len(sweep.smearing_factors) == fnd.PREDICTION_STEPS and np.allclose(
        sweep.smearing_factors, factors[-1], rtol=1e-12
    )

    short_origins = np.arange(10, 10 + fnd.SMEARING_MIN_COUNT, dtype=int)
    short_targets = np.linspace(-8.0, -5.0, 10 + fnd.SMEARING_MIN_COUNT + 7)
    short_preds = np.full((len(short_origins), fnd.PREDICTION_STEPS), -10.0)
    assert np.all(
        fnd.duan_smearing(short_targets, short_origins, short_preds)[1] == 1.0
    )

    ext_origins = np.arange(10, 10 + fnd.SMEARING_MIN_COUNT + 20, dtype=int)
    ext_targets = np.full(10 + fnd.SMEARING_MIN_COUNT + 30, 500.0)
    ext_preds = np.full((len(ext_origins), fnd.PREDICTION_STEPS), -500.0)
    var_clip, fac_clip, _ = fnd.duan_smearing(ext_targets, ext_origins, ext_preds)
    assert fac_clip[-1, 0] == pytest.approx(math.exp(fnd.SMEARING_CLIP), rel=1e-12)
    assert np.all(np.isfinite(fac_clip)) and np.all(np.isfinite(var_clip[-1]))


def test_chronos_eligible_enforces_cutoff_plus_30_day_boundary():
    boundary = fnd.CHRONOS3_TINY_CUTOFF_DAY + fnd.CONTAMINATION_MARGIN
    length = required_days(HORIZONS)
    first_idx = length - TEST_DAYS - fnd.PREDICTION_STEPS + 1

    on_end = boundary + timedelta(days=length - 1 - first_idx)
    on_boundary = make_series(length=length, end_day=on_end, seed=2)
    assert on_boundary.days[first_idx] == boundary
    assert fnd.chronos_eligible(on_boundary) is False

    after_end = boundary + timedelta(days=length - first_idx)
    after_boundary = make_series(length=length, end_day=after_end, seed=2)
    assert after_boundary.days[first_idx] == boundary + timedelta(days=1)
    assert fnd.chronos_eligible(after_boundary) is True
    assert fnd.chronos_eligible(make_series(length=TEST_DAYS + 6, seed=2)) is False

    loader_calls = 0

    def spy_loader():
        nonlocal loader_calls
        loader_calls += 1
        return ContextMeanPredictor()

    results = eval_mod.evaluate_series(
        on_boundary,
        models=pair_models(1.0, 1.5),
        horizons=(1,),
        chronos_loader=spy_loader,
    )
    assert loader_calls == 0 and results[0][0].champion == "ewma"
    assert results[0][1]["ewma"]["chronos_evaluated"] is False
    assert "chronos_load_failed" not in results[0][1]["ewma"]


def test_chronos3_walk_forward_rejects_wrong_prediction_shape_and_missing_runtime(
    monkeypatch,
):
    series = make_series(length=740, seed=13)

    class BadShapePredictor:
        predict_log_rv_medians = staticmethod(
            lambda contexts: np.zeros((len(contexts), fnd.PREDICTION_STEPS - 1))
        )
        close = staticmethod(lambda: None)

    with pytest.raises(ModelError, match="shape"):
        fnd.chronos3_walk_forward(series, BadShapePredictor())

    monkeypatch.setitem(sys.modules, "chronos", None)
    with pytest.raises(ModelError, match="not installed"):
        fnd.Chronos3TinyPredictor(fnd.FoundationSettings())


def test_chronos3_tiny_predictor_pipeline_contract_and_cache_first(monkeypatch):
    loads: list[tuple[str, dict[str, object]]] = []
    calls: list[dict[str, object]] = []
    threads: list[int] = []

    class FakePipeline:
        def predict_quantiles(self, inputs, **kwargs):
            calls.append({"count": len(inputs), **kwargs})
            quantiles = [FakeTensor(np.zeros((1, 7, 1))) for _ in inputs]
            medians = [
                FakeTensor(np.full((1, 7), float(idx))) for idx, _ in enumerate(inputs)
            ]
            return quantiles, medians

    class FakeBasePipeline:
        fail_local = False

        @classmethod
        def from_pretrained(cls, repo, **kwargs):
            loads.append((repo, dict(kwargs)))
            if cls.fail_local and kwargs.get("local_files_only"):
                raise OSError("cache miss")
            return FakePipeline()

    fake_torch = types.ModuleType("torch")
    fake_torch.set_num_threads = threads.append
    fake_torch.tensor = FakeTensor
    fake_chronos = types.ModuleType("chronos")
    fake_chronos.BaseChronosPipeline = FakeBasePipeline
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "chronos", fake_chronos)

    settings = fnd.FoundationSettings(threads=3)
    predictor = fnd.Chronos3TinyPredictor(settings)
    assert threads == [3]
    assert loads == [
        (
            fnd.CHRONOS3_TINY_REPO,
            {
                "local_files_only": True,
                "revision": fnd.CHRONOS3_TINY_REVISION,
                "device_map": "cpu",
            },
        )
    ]

    output = predictor.predict_log_rv_medians([np.zeros(64)] * (fnd.CALL_ROWS + 5))
    assert output.shape == (fnd.CALL_ROWS + 5, fnd.PREDICTION_STEPS)
    assert [call["count"] for call in calls] == [fnd.CALL_ROWS, 5]
    expected_kwargs = {
        "cross_learning": False,
        "quantile_levels": [0.5],
        "prediction_length": fnd.PREDICTION_STEPS,
        "batch_size": fnd.BATCH_SIZE,
    }
    assert all(expected_kwargs.items() <= call.items() for call in calls)
    assert predictor.predict_log_rv_medians([]).shape == (0, fnd.PREDICTION_STEPS)

    predictor.close()
    with pytest.raises(ModelError, match="closed"):
        predictor.predict_log_rv_medians([np.zeros(64)])

    FakeBasePipeline.fail_local = True
    loads.clear()
    downloaded = fnd.Chronos3TinyPredictor(settings)
    assert [item[1]["local_files_only"] for item in loads] == [True, False]
    downloaded.close()

    loads.clear()
    with pytest.raises(ModelError, match="local cache"):
        fnd.Chronos3TinyPredictor(fnd.FoundationSettings(offline=True, threads=2))
    assert [item[1]["local_files_only"] for item in loads] == [True]


def test_model_confidence_set_deterministic_tie_non_finite_and_dm_worse():
    rng = np.random.default_rng(55)
    base = 0.2 + 0.05 * rng.standard_normal(200)
    worse = base + 0.4 + 0.05 * rng.standard_normal(200)
    matrix = np.column_stack([base, worse])

    first = model_confidence_set(matrix, ("good", "bad"), seed=20261220)
    assert first == model_confidence_set(matrix, ("good", "bad"), seed=20261220)
    assert first.contains("good") is True and first.contains("bad") is False
    assert first.p_value("good") == 1.0 and first.p_value("missing") is None
    assert first.p_value("bad") is not None and first.p_value("bad") < 0.10

    tie = model_confidence_set(np.column_stack([base, base.copy()]), ("left", "right"))
    assert tie.contains("left") and tie.contains("right") and tie.p_values == (1.0, 1.0)

    with pytest.raises(EvaluationError):
        model_confidence_set(matrix, ("only_one",))

    nan_matrix = matrix.copy()
    nan_matrix[5, 0] = float("nan")
    with pytest.raises(EvaluationError, match="finite"):
        model_confidence_set(nan_matrix, ("good", "bad"))

    assert dm_hln_worse_p_value(base, worse, horizon=1, lag=5) < 0.01
    assert dm_hln_worse_p_value(worse, base, horizon=1, lag=5) > 0.99
    assert dm_hln_worse_p_value(base, base, horizon=1, lag=5) == 1.0
    assert dm_hln_worse_p_value(base[:15], worse[:15], horizon=1, lag=5) == 1.0


def test_promotion_rejects_qlike_loss_weak_dm_mcs_exclusion_and_non_finite_mcs():
    series = make_series(length=740, seed=31)
    models = pair_models(1.0, 1.6)
    win = winner_loader(series)

    loser = lambda: OracleShiftPredictor(series, noise_scale=1.8, seed=9)
    for result, _, chosen in eval_mod.evaluate_series(
        series, models=models, chronos_loader=loser
    ):
        assert result.champion == "ewma" and chosen.model == "ewma"
        ewma_q = next(item.qlike for item in result.scores if item.model == "ewma")
        assert chronos_score(result).qlike > ewma_q

    with patch.object(eval_mod, "diebold_mariano", return_value=(-1.2, 0.23)):
        weak = eval_mod.evaluate_series(
            series, models=models, horizons=(1,), chronos_loader=win
        )
    assert weak[0][0].champion == "ewma"

    excluded = ConfidenceSet(
        ("ewma", "har_rv", fnd.CHRONOS3_TINY_MODEL),
        (1.0, 0.5, 0.02),
        (True, True, False),
    )
    with patch.object(eval_mod, "model_confidence_set", return_value=excluded):
        mcs_out = eval_mod.evaluate_series(
            series, models=models, horizons=HORIZONS, chronos_loader=win
        )
    for result, _, chosen in mcs_out:
        score = chronos_score(result)
        assert result.champion == "ewma" and chosen.model == "ewma"
        assert score.in_mcs_90 is False and score.mcs_p_value == pytest.approx(0.02)

    with patch.object(
        eval_mod,
        "model_confidence_set",
        side_effect=EvaluationError("loss matrix must be finite"),
    ):
        non_finite = eval_mod.evaluate_series(
            series, models=models, horizons=HORIZONS, chronos_loader=win
        )
    for result, _, chosen in non_finite:
        score = chronos_score(result)
        assert result.champion == "ewma" and chosen.model == "ewma"
        assert score.in_mcs_90 is False and score.mcs_p_value is None


def test_promotion_var_guard_rejects_kupiec_christoffersen_and_fz0_degradation():
    series = make_series(length=740, seed=41)
    models = pair_models(1.8, 1.6)
    loader = winner_loader(series)

    def make_bt(kp: float, ip: float, var_val: float, es_val: float):
        zeros = np.zeros(TEST_DAYS, dtype=bool)
        cov = CoverageTest(TEST_DAYS, 10, 0.03, 0.1, kp, 0.1, ip, 0.2, min(kp, ip))
        return [
            VarBacktest(
                lv,
                (VarEstimate(lv, 1.0 - lv, var_val, es_val),) * TEST_DAYS,
                zeros,
                cov,
            )
            for lv in (0.95, 0.99)
        ]

    cases = [
        ((0.01, 0.5, 0.04, 0.05), (0.5, 0.5, 0.04, 0.05), "har_rv", True),
        ((0.5, 0.01, 0.04, 0.05), (0.5, 0.5, 0.04, 0.05), "har_rv", True),
        ((0.5, 0.5, 0.25, 0.35), (0.5, 0.5, 0.04, 0.05), "har_rv", True),
        (
            (0.01, 0.5, 0.04, 0.05),
            (0.01, 0.5, 0.04, 0.05),
            fnd.CHRONOS3_TINY_MODEL,
            False,
        ),
    ]
    for c_args, cl_args, expected_champ, expected_rej in cases:
        stub = lambda _s, path, levels=(0.95, 0.99), ca=c_args, cla=cl_args: (
            make_bt(*ca) if path.model == fnd.CHRONOS3_TINY_MODEL else make_bt(*cla)
        )
        with patch.object(eval_mod, "backtest_champion_var", side_effect=stub):
            res = eval_mod.evaluate_series(
                series, models=models, horizons=(1,), chronos_loader=loader
            )
        assert res[0][0].champion == expected_champ
        assert chronos_score(res[0][0]).var_guard_rejected is expected_rej

    with patch.object(eval_mod, "backtest_champion_var", side_effect=VarError("boom")):
        res_err = eval_mod.evaluate_series(
            series, models=models, horizons=(1,), chronos_loader=loader
        )
    assert res_err[0][0].champion == "har_rv"
    assert chronos_score(res_err[0][0]).var_guard_rejected is True


def test_full_win_metadata_contract_and_classical_parity():
    series = make_series(length=740, seed=53)
    models = pair_models(2.2, 1.8)
    results = eval_mod.evaluate_series(
        series, models=models, horizons=HORIZONS, chronos_loader=winner_loader(series)
    )
    records = eval_mod.model_run_records(series, results, commit="abc123")

    expected_params = {
        "hf_repo": fnd.CHRONOS3_TINY_REPO,
        "hf_revision": fnd.CHRONOS3_TINY_REVISION,
        "license": fnd.CHRONOS3_TINY_LICENSE,
        "cutoff_date": fnd.CHRONOS3_TINY_CUTOFF_DAY.isoformat(),
        "fallback_model": "har_rv",
        "selection": "daily",
        "chronos_evaluated": True,
        "chronos_revision": fnd.CHRONOS3_TINY_REVISION,
    }
    for result, params, chosen in results:
        assert result.champion == fnd.CHRONOS3_TINY_MODEL
        assert isinstance(chosen, fnd.ChronosForecastPath)
        assert chosen.live_variance is not None and chosen.live_variance > 0
        c_params = params[fnd.CHRONOS3_TINY_MODEL]
        assert expected_params.items() <= c_params.items()
        assert len(c_params["smearing_factors"]) == fnd.PREDICTION_STEPS
        assert params["ewma"]["chronos_evaluated"] is True
        assert params["ewma"]["chronos_revision"] == fnd.CHRONOS3_TINY_REVISION

    for horizon in HORIZONS:
        h_recs = [
            rec
            for rec in records
            if rec.task == eval_mod.TASK and rec.horizon_days == horizon
        ]
        champs = [rec for rec in h_recs if rec.champion]
        assert [rec.model for rec in champs] == [fnd.CHRONOS3_TINY_MODEL]
        metrics = champs[0].metrics
        assert "mcs_p_value" in metrics and metrics["in_mcs_90"] is True
        expected_guard = False if horizon == eval_mod.VAR_HORIZON else None
        assert metrics.get("var_guard_rejected") is expected_guard
        for rec in h_recs:
            json.dumps((rec.params, rec.metrics), allow_nan=False)

    eval_default = eval_mod.evaluate_series(series, models=models, horizons=HORIZONS)
    eval_none = eval_mod.evaluate_series(
        series, models=models, horizons=HORIZONS, chronos_loader=None
    )
    recs_a = eval_mod.model_run_records(series, eval_default, "c1")
    assert recs_a == eval_mod.model_run_records(series, eval_none, "c1")
    for rec in recs_a:
        assert {"chronos_evaluated", "chronos_revision"}.isdisjoint(rec.params)
        assert {"mcs_p_value", "in_mcs_90", "var_guard_rejected"}.isdisjoint(
            rec.metrics
        )


def test_disqualified_chronos_never_wins_and_metrics_are_json_safe():
    series = make_series(length=740, seed=61)
    bad = set(range(fnd.sweep_start(len(series)), len(series) + 1))
    results = eval_mod.evaluate_series(
        series,
        models=pair_models(2.0, 1.5),
        horizons=HORIZONS,
        chronos_loader=lambda: OracleShiftPredictor(series, nan_origins=bad),
    )
    records = eval_mod.model_run_records(series, results, commit="abc123")
    for result, _, _ in results:
        score = chronos_score(result)
        assert result.champion == "har_rv" and score.days == 0
        assert score.failed == TEST_DAYS and score.in_mcs_90 is False
    for rec in records:
        json.dumps((rec.metrics, rec.params), allow_nan=False)


def test_evaluate_cli_no_chronos_and_closes_loader_in_finally(monkeypatch):
    series = make_series(length=740, seed=71)
    baseline = eval_mod.evaluate_series(
        series, models=pair_models(1.5, 1.0), horizons=HORIZONS
    )
    seen: list[object] = []

    def spy_eval(current, chronos_loader=None, chronos_revision=None):
        seen.append(chronos_loader)
        return baseline

    class FakeStore:
        closed = False
        hourly_closes = staticmethod(lambda _asset: [])
        insert_model_runs = staticmethod(lambda _runs: None)
        close = lambda self: setattr(self, "closed", True)

    class TrackingLoader:
        closed_count = 0
        __call__ = staticmethod(lambda: (_ for _ in ()).throw(ModelError("no load")))

        def close(self) -> None:
            self.closed_count += 1

    store_ok = FakeStore()
    with (
        patch.object(PostgresHistoryStore, "connect", return_value=store_ok),
        patch.object(eval_mod, "daily_series", return_value=series),
        patch.object(eval_mod, "evaluate_series", side_effect=spy_eval),
        patch.object(eval_mod, "chronos_loader_from_settings") as mock_factory,
    ):
        assert eval_mod.main(["--asset", "BTC", "--no-chronos"]) == eval_mod.EXIT_OK
    assert seen == [None] and store_ok.closed is True
    mock_factory.assert_not_called()

    tracker, store_fail = TrackingLoader(), FakeStore()
    with (
        patch.object(PostgresHistoryStore, "connect", return_value=store_fail),
        patch.object(eval_mod, "chronos_loader_from_settings", return_value=tracker),
        patch.object(eval_mod, "daily_series", side_effect=EvaluationError("boom")),
    ):
        assert eval_mod.main(["--asset", "BTC"]) == eval_mod.EXIT_ASSET_FAILED
    assert tracker.closed_count == 1 and store_fail.closed is True

    monkeypatch.setenv("ML_CHRONOS_THREADS", "0")
    with patch.object(PostgresHistoryStore, "connect") as mock_connect:
        assert eval_mod.main(["--asset", "BTC"]) == eval_mod.EXIT_ABORTED
    mock_connect.assert_not_called()
