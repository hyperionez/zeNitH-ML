from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from unittest.mock import patch
from uuid import UUID, uuid4

import numpy as np
import pytest

from ml_worker.risk import forecast as forecast_module
from ml_worker.risk.forecast import regime_step
from ml_worker.risk.regime import (
    FEATURE_WARMUP_DAYS,
    LABEL_BULL,
    LABEL_CALM,
    LABEL_STRESS,
    METHOD_HMM,
    METHOD_JUMP,
    METHOD_JUMP_K3,
    METHOD_THRESHOLD,
    MIN_REGIME_DAYS,
    REGIME_ASSET,
    CausalGaussianHmm,
    RegimeError,
    RegimeSnapshotDraft,
    Standardizer,
    StatisticalJumpModel,
    VolThresholdRegime,
    _choose_champion,
    causal_regime_features,
    evaluate_regime_models,
    model_from_params,
    regime_model_runs,
    regime_snapshot,
)
from ml_worker.risk.series import VARIANCE_FLOOR, DailySeries, HourlyClose
from ml_worker.risk.store import ChampionRun, ModelRunRecord


def make_regime_series(end_day: date, length: int, seed: int = 71) -> DailySeries:
    rng = np.random.default_rng(seed)
    start_day = end_day - timedelta(days=length - 1)
    days = tuple(start_day + timedelta(days=offset) for offset in range(length))
    returns = np.empty(length, dtype=float)
    realized = np.empty(length, dtype=float)
    for index in range(length):
        block = (index // 90) % 3
        if block == 0:
            sigma = 0.012
            drift = 0.0005
        elif block == 1:
            sigma = 0.018
            drift = 0.0025
        else:
            sigma = 0.055
            drift = -0.004
        shock = float(rng.normal(drift, sigma))
        returns[index] = shock
        realized[index] = max(sigma * sigma * float(rng.uniform(0.7, 1.4)), VARIANCE_FLOOR)
    return DailySeries(REGIME_ASSET, days, returns, realized, realized)


def test_causal_regime_features_never_look_ahead_and_reject_short():
    end_day = date(2026, 12, 19)
    short = make_regime_series(end_day, FEATURE_WARMUP_DAYS - 1)
    with pytest.raises(RegimeError):
        causal_regime_features(short)

    base = make_regime_series(end_day, 200, seed=11)
    mutated_returns = base.returns.copy()
    mutated_realized = base.realized_variance.copy()
    cutoff = 130
    mutated_returns[cutoff:] *= -5.0
    mutated_returns[cutoff:] += 0.2
    mutated_realized[cutoff:] *= 20.0
    mutated = DailySeries(base.asset, base.days, mutated_returns, mutated_realized, mutated_realized)

    feat_base = causal_regime_features(base)
    feat_mutated = causal_regime_features(mutated)
    keep = cutoff - (FEATURE_WARMUP_DAYS - 1)
    assert len(feat_base.days) == 200 - (FEATURE_WARMUP_DAYS - 1)
    np.testing.assert_array_equal(feat_base.values[:keep], feat_mutated.values[:keep])
    assert not np.allclose(feat_base.values[keep:], feat_mutated.values[keep:])


def test_regime_models_are_causal_guard_label_switching_and_handle_5000_days():
    series = make_regime_series(date(2026, 12, 19), 500, seed=23)
    features = causal_regime_features(series)
    scaler = Standardizer.fit(features.values)
    scaled = scaler.apply(features.values)

    perturbed = scaled.copy()
    split = 260
    perturbed[split:] = perturbed[split:] * 3.0 + 4.0

    for model in (
        VolThresholdRegime().fit(scaled),
        CausalGaussianHmm().fit(scaled),
        StatisticalJumpModel(2, 10.0).fit(scaled, seed=1),
        StatisticalJumpModel(2, 10.0).fit(scaled, seed=99),
        StatisticalJumpModel(3, 10.0).fit(scaled, seed=7),
    ):
        assert model.labels[-1] == LABEL_STRESS
        if isinstance(model, StatisticalJumpModel):
            stress_scores = model.centers[:, [2, 3, 4]].sum(axis=1)
            assert stress_scores[-1] == pytest.approx(float(stress_scores.max()))
            if model.state_count == 3:
                assert model.labels == (LABEL_CALM, LABEL_BULL, LABEL_STRESS)
                assert model.centers[1, 1] >= model.centers[0, 1]
        if isinstance(model, CausalGaussianHmm):
            stress_scores = model.means[:, [2, 3, 4]].sum(axis=1)
            assert stress_scores[1] >= stress_scores[0]

        states_a, probs_a = model.predict(scaled)
        states_b, probs_b = model.predict(perturbed)
        np.testing.assert_array_equal(states_a[:split], states_b[:split])
        np.testing.assert_allclose(probs_a[:split], probs_b[:split], atol=1e-12)

    long_series = make_regime_series(date(2026, 12, 19), 5000, seed=31)
    long_features = causal_regime_features(long_series)
    long_scaled = Standardizer.fit(long_features.values).apply(long_features.values)
    jump_long = StatisticalJumpModel(2, 25.0).fit(long_scaled[:1000])
    states_long, probs_long = jump_long.predict(long_scaled)
    assert len(states_long) == len(long_scaled)
    assert np.isfinite(probs_long).all()
    assert ((probs_long >= 0.0) & (probs_long <= 1.0)).all()
    np.testing.assert_allclose(probs_long.sum(axis=1), np.ones(len(long_scaled)), atol=1e-12)


def test_choose_champion_criteria_and_params_round_trip():
    assert (
        _choose_champion(
            {
                METHOD_JUMP: {"transitions_per_year": 4.0, "rv_mann_whitney_p": 0.001},
                METHOD_HMM: {"transitions_per_year": 9.0, "rv_mann_whitney_p": 0.001},
            }
        )
        == METHOD_JUMP
    )
    assert (
        _choose_champion(
            {
                METHOD_JUMP: {"transitions_per_year": 12.0, "rv_mann_whitney_p": 0.001},
                METHOD_HMM: {"transitions_per_year": 5.0, "rv_mann_whitney_p": 0.01},
            }
        )
        == METHOD_HMM
    )
    assert (
        _choose_champion(
            {
                METHOD_JUMP: {"transitions_per_year": 3.0, "rv_mann_whitney_p": 0.2},
                METHOD_HMM: {"transitions_per_year": 5.0, "rv_mann_whitney_p": 0.02},
            }
        )
        == METHOD_HMM
    )
    assert (
        _choose_champion(
            {
                METHOD_JUMP: {"transitions_per_year": 3.0, "rv_mann_whitney_p": 0.3},
                METHOD_HMM: {"transitions_per_year": 5.0, "rv_mann_whitney_p": 0.4},
            }
        )
        == METHOD_THRESHOLD
    )

    series = make_regime_series(date(2026, 12, 19), MIN_REGIME_DAYS, seed=41)
    result = evaluate_regime_models(series)
    assert result.champion in (METHOD_JUMP, METHOD_HMM, METHOD_THRESHOLD)
    runs = regime_model_runs(result, "commit7c2")
    assert len(runs) == 4
    assert sum(1 for run in runs if run.champion) == 1

    for run in runs:
        model, scaler = model_from_params(run.params)
        assert model.name == run.model
        draft = regime_snapshot(series, run.params, date(2026, 12, 20), uuid4())
        assert 0.0 <= draft.stress_prob <= 1.0
        assert sum(draft.state_probs.values()) == pytest.approx(1.0, abs=1e-9)
        assert draft.state_label in draft.state_probs

    with pytest.raises(RegimeError):
        evaluate_regime_models(make_regime_series(date(2026, 12, 19), MIN_REGIME_DAYS - 1))


@dataclass
class FakeRegimeStore:
    closes: list[HourlyClose]
    has_today: bool = False
    champion: ChampionRun | None = None
    inserted_runs: list[ModelRunRecord] = field(default_factory=list)
    snapshots: list[RegimeSnapshotDraft] = field(default_factory=list)

    def hourly_closes(self, asset: str) -> list[HourlyClose]:
        return list(self.closes)

    def has_regime_snapshot(self, asset: str, as_of_date: date) -> bool:
        return self.has_today

    def latest_regime_champion(self, asset: str) -> ChampionRun | None:
        return self.champion

    def insert_model_runs(self, runs) -> list[UUID]:
        self.inserted_runs.extend(runs)
        return [uuid4() for _ in runs]

    def insert_regime_snapshot(self, draft: RegimeSnapshotDraft) -> bool:
        self.snapshots.append(draft)
        return True


def test_regime_step_skips_existing_or_incomplete_yesterday_and_reuses_champion():
    yesterday = date(2026, 12, 19)
    valid_from = datetime(2026, 12, 20, 0, 0, tzinfo=UTC)
    now_value = datetime(2026, 12, 20, 0, 10, tzinfo=UTC)
    series = make_regime_series(yesterday, 200, seed=55)
    features = causal_regime_features(series)
    scaler = Standardizer.fit(features.values)
    model = StatisticalJumpModel(2, 10.0).fit(scaler.apply(features.values))
    params = {
        "method": METHOD_JUMP,
        "state_count": 2,
        "labels": list(model.labels),
        "jump_penalty": 10.0,
        "standardizer": scaler.params(),
        "model": model.params(),
    }
    fresh = ChampionRun(uuid4(), METHOD_JUMP, params, now_value - timedelta(days=1))

    store_done = FakeRegimeStore([], has_today=True, champion=fresh)
    assert regime_step(store_done, object(), valid_from, lambda: now_value, "c1") is None

    store_reuse = FakeRegimeStore([], has_today=False, champion=fresh)
    with (
        patch.object(forecast_module, "backfill_asset"),
        patch.object(forecast_module, "daily_series", return_value=series),
    ):
        draft = regime_step(store_reuse, object(), valid_from, lambda: now_value, "c1")
    assert draft is not None
    assert draft.as_of_date == date(2026, 12, 20)
    assert draft.method == METHOD_JUMP
    assert len(store_reuse.inserted_runs) == 0
    assert len(store_reuse.snapshots) == 1

    stale_series = make_regime_series(yesterday - timedelta(days=1), 200, seed=55)
    store_stale = FakeRegimeStore([], has_today=False, champion=fresh)
    with (
        patch.object(forecast_module, "backfill_asset"),
        patch.object(forecast_module, "daily_series", return_value=stale_series),
    ):
        assert regime_step(store_stale, object(), valid_from, lambda: now_value, "c1") is None
