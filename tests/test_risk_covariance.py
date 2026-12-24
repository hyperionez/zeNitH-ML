import math
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from unittest.mock import patch
from uuid import UUID, uuid4

import numpy as np
import pytest
from scipy import stats

from ml_worker.risk import covariance as cov_module
from ml_worker.risk import forecast as forecast_module
from ml_worker.risk.covariance import (
    DCC_MAX_PERSISTENCE,
    FHS_CHOLESKY,
    FHS_DIRECT,
    METHOD_DCC,
    METHOD_LW_CC,
    METHOD_SAMPLE,
    TIER_CORE,
    TIER_SHORT,
    CorrelationSnapshotDraft,
    CovarianceError,
    DccEstimate,
    align_core,
    dcc_correlation_path,
    extend_with_short_history,
    fit_dcc_garch,
    forecast_daily_correlation,
    ledoit_wolf_constant_corr,
    pack_upper_triangle,
    project_to_psd_correlation,
    standardize_returns,
    unpack_upper_triangle,
)
from ml_worker.risk.covariance_eval import (
    PRIMARY_LEVEL,
    ModelScores,
    ProfileScores,
    _beats,
    _cholesky_wins,
    diebold_mariano_nw,
    evaluate_covariance_models,
    fz0_losses,
)
from ml_worker.risk.forecast import correlation_step
from ml_worker.risk.series import VARIANCE_FLOOR, DailySeries, HourlyClose, hourly_log_returns
from ml_worker.risk.store import ChampionRun, ModelRunRecord, PostgresHistoryStore


def make_series(
    asset: str, end_day: date, returns: np.ndarray
) -> DailySeries:
    length = len(returns)
    start_day = end_day - timedelta(days=length - 1)
    days = tuple(start_day + timedelta(days=offset) for offset in range(length))
    realized = np.maximum(returns**2, VARIANCE_FLOOR)
    return DailySeries(asset, days, returns.astype(float), realized, realized)


def make_hourly_from_daily(end_day: date, returns: np.ndarray) -> list[HourlyClose]:
    length = len(returns)
    first_day = end_day - timedelta(days=length)
    price = 100.0
    bars: list[HourlyClose] = []
    for day_offset in range(length + 1):
        current = first_day + timedelta(days=day_offset)
        day_start = datetime(current.year, current.month, current.day, 0, 0, tzinfo=UTC)
        step = 0.0 if day_offset == 0 else float(returns[day_offset - 1]) / 24.0
        for hour in range(24):
            price = max(1.0, price * math.exp(step))
            bars.append(HourlyClose(day_start + timedelta(hours=hour), price, price * 1.002, price * 0.998))
    return bars


def manual_ledoit_wolf_cc(returns: np.ndarray) -> tuple[float, float, np.ndarray]:
    observations, count = returns.shape
    centered = returns - returns.mean(axis=0)
    sample = np.zeros((count, count))
    for row in range(count):
        for col in range(count):
            sample[row, col] = float(np.mean(centered[:, row] * centered[:, col]))
    deviations = np.sqrt(np.diag(sample))
    corr_sum = 0.0
    for row in range(count):
        for col in range(count):
            if row != col:
                corr_sum += sample[row, col] / (deviations[row] * deviations[col])
    r_bar = corr_sum / (count * (count - 1))
    target = np.zeros((count, count))
    for row in range(count):
        for col in range(count):
            target[row, col] = sample[row, col] if row == col else r_bar * deviations[row] * deviations[col]
    pi_hat = 0.0
    rho_hat = 0.0
    for row in range(count):
        for col in range(count):
            pi_ij = float(np.mean((centered[:, row] * centered[:, col] - sample[row, col]) ** 2))
            pi_hat += pi_ij
            if row == col:
                rho_hat += pi_ij
            else:
                theta_ii = float(
                    np.mean(
                        (centered[:, row] ** 2 - sample[row, row])
                        * (centered[:, row] * centered[:, col] - sample[row, col])
                    )
                )
                theta_jj = float(
                    np.mean(
                        (centered[:, col] ** 2 - sample[col, col])
                        * (centered[:, row] * centered[:, col] - sample[row, col])
                    )
                )
                rho_hat += 0.5 * r_bar * (
                    deviations[col] / deviations[row] * theta_ii
                    + deviations[row] / deviations[col] * theta_jj
                )
    gamma_hat = float(np.sum((target - sample) ** 2))
    delta = 1.0 if gamma_hat <= 1e-15 else float(np.clip((pi_hat - rho_hat) / gamma_hat / observations, 0.0, 1.0))
    shrunk = delta * target + (1.0 - delta) * sample
    scale = np.sqrt(np.diag(shrunk))
    corr = shrunk / np.outer(scale, scale)
    np.fill_diagonal(corr, 1.0)
    return delta, r_bar, corr


def test_ledoit_wolf_matches_manual_formula_and_handles_zero_gamma():
    rng = np.random.default_rng(101)
    factors = rng.normal(0.0, 0.02, size=(120, 4))
    mixing = np.array(
        [
            [1.0, 0.4, 0.2, 0.1],
            [0.3, 1.0, 0.5, 0.2],
            [0.1, 0.2, 1.0, 0.6],
            [0.0, 0.1, 0.3, 1.0],
        ]
    )
    returns = factors @ mixing.T

    estimate = ledoit_wolf_constant_corr(returns)
    expected_delta, expected_r_bar, expected_corr = manual_ledoit_wolf_cc(returns)

    assert estimate.delta == pytest.approx(expected_delta, abs=1e-12)
    assert estimate.r_bar == pytest.approx(expected_r_bar, abs=1e-12)
    np.testing.assert_allclose(estimate.correlation, expected_corr, atol=1e-12)
    assert 0.0 <= estimate.delta <= 1.0

    two_asset = returns[:, :2]
    degenerate = ledoit_wolf_constant_corr(two_asset)
    assert degenerate.delta == pytest.approx(1.0, abs=1e-12)
    expected_two = np.corrcoef(two_asset.T)
    np.testing.assert_allclose(degenerate.correlation, expected_two, atol=1e-12)

    constant = np.column_stack([returns[:, 0], np.zeros(len(returns))])
    with pytest.raises(CovarianceError):
        ledoit_wolf_constant_corr(constant)


def test_dcc_garch_respects_constraints_and_fallbacks():
    rng = np.random.default_rng(202)
    days = 400
    residuals = np.empty((days, 3))
    q_bar = np.array([[1.0, 0.4, 0.3], [0.4, 1.0, 0.5], [0.3, 0.5, 1.0]])
    q_state = q_bar.copy()
    true_a, true_b = 0.08, 0.86
    for day in range(days):
        scale = 1.0 / np.sqrt(np.diag(q_state))
        corr = q_state * np.outer(scale, scale)
        lower = np.linalg.cholesky(corr)
        shock = lower @ rng.normal(size=3)
        residuals[day] = shock
        q_state = (1.0 - true_a - true_b) * q_bar + true_a * np.outer(shock, shock) + true_b * q_state

    estimate = fit_dcc_garch(residuals, q_bar)
    assert estimate.converged
    assert estimate.a >= 0.0
    assert estimate.b >= 0.0
    assert estimate.a + estimate.b <= DCC_MAX_PERSISTENCE + 1e-9

    path = dcc_correlation_path(residuals[:10], q_bar, estimate.a, estimate.b)
    assert len(path) == 11
    for mat in path:
        np.testing.assert_allclose(mat, mat.T, atol=1e-12)
        np.testing.assert_allclose(np.diag(mat), np.ones(3), atol=1e-12)

    yesterday = date(2026, 12, 19)
    series_map = {
        "BTC": make_series("BTC", yesterday, rng.normal(0.0, 0.02, size=760)),
        "ETH": make_series("ETH", yesterday, rng.normal(0.0, 0.025, size=760)),
        "SOL": make_series("SOL", yesterday, rng.normal(0.0, 0.03, size=760)),
    }
    as_of = date(2026, 12, 20)
    run_id = uuid4()

    with patch.object(cov_module, "fit_dcc_garch", return_value=DccEstimate(5e-5, 0.8, True)):
        degenerate_snap = forecast_daily_correlation(series_map, METHOD_DCC, FHS_CHOLESKY, as_of, run_id)
    assert degenerate_snap.method == METHOD_LW_CC
    assert degenerate_snap.fallback_reason == "dcc_degenerate_a"
    assert degenerate_snap.metadata["fhs_mode"] == FHS_DIRECT

    with patch.object(cov_module, "fit_dcc_garch", return_value=DccEstimate(0.05, 0.85, False)):
        failed_snap = forecast_daily_correlation(series_map, METHOD_DCC, FHS_CHOLESKY, as_of, run_id)
    assert failed_snap.method == METHOD_LW_CC
    assert failed_snap.fallback_reason == "dcc_not_converged"
    assert failed_snap.metadata["fhs_mode"] == FHS_DIRECT


def test_project_to_psd_and_pack_unpack_upper_triangle():
    indefinite = np.array(
        [
            [1.0, 0.9, 0.9],
            [0.9, 1.0, -0.9],
            [0.9, -0.9, 1.0],
        ]
    )
    projected, smallest, changed = project_to_psd_correlation(indefinite)
    assert changed is True
    assert smallest < 0.0
    np.testing.assert_allclose(projected, projected.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(projected), np.ones(3), atol=1e-12)
    assert float(np.linalg.eigvalsh(projected).min()) > 0.0

    valid = np.array(
        [
            [1.0, 0.25, -0.1, 0.4],
            [0.25, 1.0, 0.35, -0.2],
            [-0.1, 0.35, 1.0, 0.55],
            [0.4, -0.2, 0.55, 1.0],
        ]
    )
    unchanged, smallest_valid, was_changed = project_to_psd_correlation(valid)
    assert was_changed is False
    assert smallest_valid > 0.0
    np.testing.assert_allclose(unchanged, valid, atol=1e-12)

    packed = pack_upper_triangle(valid)
    np.testing.assert_allclose(packed, np.array([0.25, -0.1, 0.4, 0.35, -0.2, 0.55]), atol=1e-15)
    unpacked = unpack_upper_triangle(4, packed)
    np.testing.assert_allclose(unpacked, valid, atol=1e-15)

    with pytest.raises(CovarianceError):
        unpack_upper_triangle(1, [])
    with pytest.raises(CovarianceError):
        unpack_upper_triangle(4, [0.1, 0.2])


def test_align_core_drops_non_overlapping_asset_and_short_extension_shrinks():
    rng = np.random.default_rng(303)
    end_day = date(2026, 12, 19)
    btc = make_series("BTC", end_day, rng.normal(0.0, 0.02, size=800))
    eth = make_series("ETH", end_day, rng.normal(0.0, 0.02, size=800))
    shifted_end = end_day - timedelta(days=200)
    old_coin = make_series("OLD", shifted_end, rng.normal(0.0, 0.02, size=800))
    short_coin = make_series("NEW", end_day, rng.normal(0.0, 0.03, size=100))

    aligned = align_core({"BTC": btc, "ETH": eth, "OLD": old_coin, "NEW": short_coin})
    assert aligned.assets == ("BTC", "ETH")
    assert len(aligned.days) == 800

    many = {
        f"COIN{index:02d}": make_series(
            f"COIN{index:02d}", end_day, rng.normal(0.0, 0.02, size=740 + (index % 5))
        )
        for index in range(68)
    }
    capped_core = align_core(many)
    assert len(capped_core.assets) == 64

    core_corr = np.array([[1.0, 0.6], [0.6, 1.0]])
    assets, tiers, extended = extend_with_short_history(
        ["BTC", "ETH"],
        core_corr,
        0.6,
        {"BTC": btc, "ETH": eth, "NEW": short_coin},
        ["NEW"],
    )
    assert assets == ["BTC", "ETH", "NEW"]
    assert tiers == [TIER_CORE, TIER_CORE, TIER_SHORT]
    assert extended[0, 1] == pytest.approx(0.6)
    pair_btc_new = float(np.corrcoef(btc.returns[-100:], short_coin.returns)[0, 1])
    expected_btc_new = (100.0 / 730.0) * pair_btc_new + (1.0 - 100.0 / 730.0) * 0.6
    assert extended[0, 2] == pytest.approx(expected_btc_new, abs=1e-12)
    np.testing.assert_allclose(extended, extended.T, atol=1e-15)


def test_fz0_losses_matches_manual_and_homogeneity():
    returns = np.array([-0.08, -0.02, 0.03])
    var = np.array([0.05, 0.05, 0.05])
    es = np.array([0.07, 0.07, 0.07])
    alpha = 0.05

    losses = fz0_losses(returns, var, es, alpha)
    expected_hit = -(1.0 / (alpha * (-0.07))) * (-0.05 - (-0.08)) + (-0.05) / (-0.07) + math.log(0.07) - 1.0
    expected_miss = (-0.05) / (-0.07) + math.log(0.07) - 1.0
    assert losses[0] == pytest.approx(expected_hit, abs=1e-12)
    assert losses[1] == pytest.approx(expected_miss, abs=1e-12)
    assert losses[2] == pytest.approx(expected_miss, abs=1e-12)

    scale = 2.5
    scaled = fz0_losses(returns * scale, var * scale, es * scale, alpha)
    np.testing.assert_allclose(scaled - losses, np.full(3, math.log(scale)), atol=1e-12)

    inf_losses = fz0_losses(
        np.array([-0.02, -0.02]),
        np.array([math.inf, 0.05]),
        np.array([math.inf, math.inf]),
        alpha,
    )
    assert np.isnan(inf_losses).all()


def test_diebold_mariano_nw_and_champion_selection_rules():
    rng = np.random.default_rng(404)
    baseline = rng.normal(1.0, 0.05, size=200)
    candidate = baseline - 0.04 + rng.normal(0.0, 0.02, size=200)

    stat, p_val = diebold_mariano_nw(candidate, baseline, max_lag=5)
    diff = candidate - baseline
    mean = float(diff.mean())
    centered = diff - mean
    gamma0 = float(centered @ centered) / len(diff)
    long_run = gamma0
    for lag in range(1, 6):
        weight = 1.0 - lag / 6.0
        long_run += 2.0 * weight * float(centered[lag:] @ centered[:-lag]) / len(diff)
    expected_stat = mean / math.sqrt(long_run / len(diff))
    assert stat == pytest.approx(expected_stat, abs=1e-12)
    assert p_val == pytest.approx(float(stats.norm.cdf(expected_stat)), abs=1e-12)
    assert p_val < 0.05

    assert diebold_mariano_nw(np.array([1.0, 2.0]), np.array([1.5, 2.5]), max_lag=5) == (0.0, 1.0)
    assert diebold_mariano_nw(np.ones(50), np.ones(50), max_lag=5) == (0.0, 1.0)

    good_violations = [index % 20 == 0 for index in range(365)]
    bad_violations = [index < 60 for index in range(365)]

    def build_scores(method: str, qlike_offsets: dict[str, float], fz0_offsets: dict[str, float], violations: list[bool], failures: int = 0) -> ModelScores:
        scores = ModelScores(method, attempts=365, failures=failures)
        noise = rng.normal(0.0, 0.01, size=365)
        for profile in ("EW", "INV_VOL", "BTC_CORE"):
            ps = ProfileScores()
            ps.qlike = list(1.0 + qlike_offsets[profile] + noise)
            ps.fz0[PRIMARY_LEVEL] = list(0.5 + fz0_offsets[profile] + noise)
            ps.violations[PRIMARY_LEVEL] = list(violations)
            scores.profiles[profile] = ps
        return scores

    incumbent = build_scores(METHOD_SAMPLE, {"EW": 0.0, "INV_VOL": 0.0, "BTC_CORE": 0.0}, {"EW": 0.0, "INV_VOL": 0.0, "BTC_CORE": 0.0}, good_violations)
    one_win = build_scores(METHOD_LW_CC, {"EW": -0.2, "INV_VOL": 0.0, "BTC_CORE": 0.0}, {"EW": 0.0, "INV_VOL": 0.0, "BTC_CORE": 0.0}, good_violations)
    two_wins = build_scores(METHOD_LW_CC, {"EW": -0.2, "INV_VOL": -0.2, "BTC_CORE": 0.0}, {"EW": 0.0, "INV_VOL": 0.0, "BTC_CORE": 0.0}, good_violations)
    worse_other_metric = build_scores(METHOD_LW_CC, {"EW": -0.2, "INV_VOL": -0.2, "BTC_CORE": 0.0}, {"EW": 0.2, "INV_VOL": 0.0, "BTC_CORE": 0.0}, good_violations)
    failed_coverage = build_scores(METHOD_LW_CC, {"EW": -0.2, "INV_VOL": -0.2, "BTC_CORE": 0.0}, {"EW": 0.0, "INV_VOL": 0.0, "BTC_CORE": 0.0}, bad_violations)
    too_many_failures = build_scores(METHOD_LW_CC, {"EW": -0.2, "INV_VOL": -0.2, "BTC_CORE": 0.0}, {"EW": 0.0, "INV_VOL": 0.0, "BTC_CORE": 0.0}, good_violations, failures=20)

    assert _beats(one_win, incumbent)[0] is False
    assert _beats(two_wins, incumbent)[0] is True
    assert _beats(worse_other_metric, incumbent)[0] is False
    assert _beats(failed_coverage, incumbent)[0] is False
    assert _beats(too_many_failures, incumbent)[0] is False

    two_wins.cholesky_fz0 = {
        "EW": list(np.asarray(two_wins.profiles["EW"].fz0[PRIMARY_LEVEL]) - 0.1),
        "INV_VOL": list(np.asarray(two_wins.profiles["INV_VOL"].fz0[PRIMARY_LEVEL]) - 0.1),
        "BTC_CORE": list(np.asarray(two_wins.profiles["BTC_CORE"].fz0[PRIMARY_LEVEL]) + 0.05),
    }
    two_wins.cholesky_violations = {profile: list(good_violations) for profile in ("EW", "INV_VOL", "BTC_CORE")}
    assert _cholesky_wins(two_wins) is True


def test_evaluate_covariance_models_end_to_end_and_idempotent_store_insert():
    rng = np.random.default_rng(505)
    end_day = date(2026, 12, 19)
    days = 760
    common = rng.normal(0.0, 0.015, size=days)
    btc_ret = common + rng.normal(0.0, 0.012, size=days)
    eth_ret = 1.1 * common + rng.normal(0.0, 0.015, size=days)
    series_map = {
        "BTC": make_series("BTC", end_day, btc_ret),
        "ETH": make_series("ETH", end_day, eth_ret),
    }
    hourly_map = {
        "BTC": make_hourly_from_daily(end_day, btc_ret),
        "ETH": make_hourly_from_daily(end_day, eth_ret),
    }
    assert len(hourly_log_returns(hourly_map["BTC"])) == days

    result = evaluate_covariance_models(series_map, hourly_map, test_days=60)
    assert result.champion in (METHOD_SAMPLE, METHOD_LW_CC, METHOD_DCC)
    assert result.fhs_mode in (FHS_DIRECT, FHS_CHOLESKY)
    assert result.core_assets == ("BTC", "ETH")
    assert len(result.data_snapshot) == 32
    assert set(result.model_metrics) == {METHOD_SAMPLE, METHOD_LW_CC, METHOD_DCC}

    class FakeCursor:
        def __init__(self, rowcounts: list[int]) -> None:
            self.rowcounts = iter(rowcounts)
            self.rowcount = 0
            self.executed: list[tuple[str, tuple[object, ...]]] = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql: str, params: tuple[object, ...]) -> None:
            self.executed.append((sql, params))
            self.rowcount = next(self.rowcounts)

    class FakeConnection:
        def __init__(self, rowcounts: list[int]) -> None:
            self.cur = FakeCursor(rowcounts)
            self.commits = 0

        def cursor(self):
            return self.cur

        def commit(self) -> None:
            self.commits += 1

        def rollback(self) -> None:
            pass

    conn = FakeConnection([1, 0])
    store = PostgresHistoryStore(conn)
    draft = CorrelationSnapshotDraft(
        as_of_date=date(2026, 12, 20),
        model_run_id=uuid4(),
        method=METHOD_LW_CC,
        assets=("BTC", "ETH"),
        asset_tiers=(TIER_CORE, TIER_CORE),
        matrix_upper=(0.65,),
        fallback_reason=None,
        metadata={"fhs_mode": FHS_DIRECT},
    )
    assert store.insert_correlation_snapshot(draft) is True
    assert store.insert_correlation_snapshot(draft) is False
    assert "ON CONFLICT (as_of_date) DO NOTHING" in conn.cur.executed[0][0]


@dataclass
class FakeCorrelationStore:
    assets: list[str]
    closes: dict[str, list[HourlyClose]]
    has_today: bool = False
    champion: ChampionRun | None = None
    inserted_runs: list[ModelRunRecord] = field(default_factory=list)
    snapshots: list[CorrelationSnapshotDraft] = field(default_factory=list)

    def forecast_assets(self) -> list[str]:
        return list(self.assets)

    def hourly_closes(self, asset: str) -> list[HourlyClose]:
        return list(self.closes.get(asset, []))

    def has_correlation_snapshot(self, as_of_date: date) -> bool:
        return self.has_today

    def latest_covariance_champion(self) -> ChampionRun | None:
        return self.champion

    def insert_model_runs(self, runs) -> list[UUID]:
        self.inserted_runs.extend(runs)
        return [uuid4() for _ in runs]

    def insert_correlation_snapshot(self, draft: CorrelationSnapshotDraft) -> bool:
        self.snapshots.append(draft)
        return True


def test_correlation_step_reuses_fresh_champion_and_refits_when_core_changes():
    rng = np.random.default_rng(606)
    yesterday = date(2026, 12, 19)
    valid_from = datetime(2026, 12, 20, 0, 0, tzinfo=UTC)
    now_value = datetime(2026, 12, 20, 0, 10, tzinfo=UTC)
    closes = {
        "BTC": make_hourly_from_daily(yesterday, rng.normal(0.0, 0.02, size=740)),
        "ETH": make_hourly_from_daily(yesterday, rng.normal(0.0, 0.025, size=740)),
    }
    fresh_champion = ChampionRun(
        run_id=uuid4(),
        model=METHOD_LW_CC,
        params={"core_assets": ["BTC", "ETH"], "fhs_mode": FHS_DIRECT},
        created_at=now_value - timedelta(days=2),
    )
    store = FakeCorrelationStore(["BTC", "ETH"], closes, champion=fresh_champion)
    draft = correlation_step(store, valid_from, lambda: now_value, "commit1")
    assert draft is not None
    assert draft.method == METHOD_LW_CC
    assert len(store.inserted_runs) == 0
    assert len(store.snapshots) == 1

    store_done = FakeCorrelationStore(["BTC", "ETH"], closes, has_today=True, champion=fresh_champion)
    assert correlation_step(store_done, valid_from, lambda: now_value, "commit1") is None

    changed_core = ChampionRun(
        run_id=uuid4(),
        model=METHOD_LW_CC,
        params={"core_assets": ["BTC", "SOL"], "fhs_mode": FHS_DIRECT},
        created_at=now_value - timedelta(days=1),
    )
    store_changed = FakeCorrelationStore(["BTC", "ETH"], closes, champion=changed_core)
    with patch.object(
        forecast_module,
        "evaluate_covariance_models",
        return_value=evaluate_covariance_models(
            {
                "BTC": make_series("BTC", yesterday, rng.normal(0.0, 0.02, size=740)),
                "ETH": make_series("ETH", yesterday, rng.normal(0.0, 0.02, size=740)),
            },
            closes,
            test_days=40,
        ),
    ) as mock_eval:
        draft_refit = correlation_step(store_changed, valid_from, lambda: now_value, "commit1")
    assert draft_refit is not None
    assert mock_eval.call_count == 1
    assert len(store_changed.inserted_runs) == 3
