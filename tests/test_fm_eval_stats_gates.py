import math
from datetime import date, timedelta

import numpy as np
import pytest
from scipy import stats

from fm_eval.data import AssetDataset, DailyOhlcv
from fm_eval.gates import ForecastSeries, build_panel
from fm_eval.registry import MODEL_REGISTRY
from fm_eval.stats import (
    benjamini_hochberg,
    dm_hln_one_sided,
    holm_bonferroni,
    mincer_zarnowitz_hac,
    model_confidence_set,
    panel_block_bootstrap,
    var_score,
)
from ml_worker.risk.series import DailySeries


def test_holm_bonferroni_exact_monotonic_and_nonfinite():
    adjusted = holm_bonferroni([0.01, 0.04, 0.03, 0.005])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06, 0.02], abs=1e-12)

    with_disqualified = holm_bonferroni([0.01, float("nan"), 0.02, float("inf")])
    assert with_disqualified == pytest.approx([0.04, 1.0, 0.06, 1.0], abs=1e-12)

    assert holm_bonferroni([]) == []


def test_benjamini_hochberg_exact_monotonic_and_nonfinite():
    adjusted = benjamini_hochberg([0.01, 0.04, 0.03, 0.005])
    assert adjusted == pytest.approx([0.02, 0.04, 0.04, 0.02], abs=1e-12)

    with_nonfinite = benjamini_hochberg([0.01, float("nan"), 0.05])
    assert with_nonfinite == pytest.approx([0.03, 1.0, 0.075], abs=1e-12)

    assert benjamini_hochberg([]) == []


def test_mincer_zarnowitz_hac_exact_unbiased_biased_and_edge_cases():
    forecasts = np.linspace(0.001, 0.010, 200)
    exact = mincer_zarnowitz_hac(forecasts, forecasts, lag=5)
    assert exact.alpha == pytest.approx(0.0, abs=1e-12)
    assert exact.beta == pytest.approx(1.0, abs=1e-12)
    assert exact.wald_stat == 0.0
    assert exact.wald_p == 1.0

    rng = np.random.default_rng(11)
    noise = rng.normal(0.0, 0.0005, size=200)
    unbiased = mincer_zarnowitz_hac(forecasts + noise, forecasts, lag=5)
    assert unbiased.alpha == pytest.approx(0.0, abs=0.001)
    assert unbiased.beta == pytest.approx(1.0, abs=0.1)
    assert unbiased.wald_p is not None and unbiased.wald_p > 0.05

    biased = mincer_zarnowitz_hac(2.0 * forecasts + noise, forecasts, lag=5)
    assert biased.beta == pytest.approx(2.0, abs=0.1)
    assert biased.wald_p is not None and biased.wald_p < 0.01

    exact_biased = mincer_zarnowitz_hac(2.0 * forecasts, forecasts, lag=5)
    assert exact_biased.wald_stat is None
    assert exact_biased.wald_p is None

    short = mincer_zarnowitz_hac(forecasts[:8], forecasts[:8], lag=5)
    assert short.wald_stat is None and short.wald_p is None

    constant = mincer_zarnowitz_hac(forecasts + noise, np.ones(200), lag=5)
    assert constant.wald_stat is None and constant.wald_p is None


def test_dm_hln_one_sided_direction_correction_and_guards():
    rng = np.random.default_rng(17)
    count = 200
    comparator = 1.0 + rng.normal(0.0, 0.1, size=count)
    better_candidate = 0.7 + rng.normal(0.0, 0.1, size=count)

    better = dm_hln_one_sided(comparator, better_candidate, horizon=1)
    assert better.statistic > 0.0
    assert better.p_better < 0.001
    assert better.p_worse > 0.999
    assert better.p_better + better.p_worse == pytest.approx(1.0, abs=1e-12)

    worse = dm_hln_one_sided(better_candidate, comparator, horizon=1)
    assert worse.statistic == pytest.approx(-better.statistic, abs=1e-12)
    assert worse.p_worse < 0.001

    horizon = 7
    lag = horizon - 1
    diff = comparator - better_candidate
    centered = diff - diff.mean()
    lrv = float(centered @ centered) / count
    for step in range(1, lag + 1):
        weight = 1.0 - step / (lag + 1)
        lrv += 2.0 * weight * float(centered[step:] @ centered[:-step]) / count
    hln = math.sqrt((count + 1 - 2 * horizon + horizon * (horizon - 1) / count) / count)
    expected_stat = hln * float(diff.mean()) / math.sqrt(lrv / count)
    h7 = dm_hln_one_sided(comparator, better_candidate, horizon=horizon)
    assert h7.lag == lag
    assert h7.statistic == pytest.approx(expected_stat, rel=1e-12)
    assert h7.p_better == pytest.approx(
        float(stats.t.sf(expected_stat, df=count - 1)), abs=1e-12
    )

    short = dm_hln_one_sided(comparator[:15], better_candidate[:15], horizon=1)
    assert (short.statistic, short.p_better, short.p_worse) == (0.0, 1.0, 1.0)

    zero_var = dm_hln_one_sided(np.ones(50), np.ones(50), horizon=1)
    assert (zero_var.statistic, zero_var.p_better, zero_var.p_worse) == (0.0, 1.0, 1.0)


def test_model_confidence_set_deterministic_and_eliminates_inferior():
    rng = np.random.default_rng(29)
    length = 150
    base = rng.normal(0.5, 0.05, size=length)
    losses = np.column_stack(
        [
            base,
            base + rng.normal(0.002, 0.02, size=length),
            base + 0.6 + rng.normal(0.0, 0.05, size=length),
        ]
    )
    names = ("best", "close", "worst")
    first = model_confidence_set(losses, names, resamples=500, seed=20261220)
    second = model_confidence_set(losses, names, resamples=500, seed=20261220)
    assert first == second
    assert first.p_values[0] == 1.0
    assert first.ranks[0] == 1
    assert first.included[0] is True
    assert first.p_values[2] < 0.10
    assert first.included[2] is False
    assert first.ranks[2] == 3

    single = model_confidence_set(losses[:, :1], ("only",))
    assert single.p_values == (1.0,)
    assert single.included == (True,)

    empty = model_confidence_set(np.empty((20, 0), dtype=float), ())
    assert empty.models == ()
    assert empty.p_values == ()
    assert empty.ranks == ()
    assert empty.included == ()
    assert empty.observations == 20

    nan_losses = losses.copy()
    nan_losses[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        model_confidence_set(nan_losses, names)

    with pytest.raises(ValueError):
        model_confidence_set(losses, ("only_two", "names"))


def test_panel_block_bootstrap_deterministic_and_correlated_cross_section():
    rng = np.random.default_rng(31)
    days = 200
    common_shock = rng.normal(0.08, 0.06, size=days)
    differences = {
        739000 + offset: [
            float(common_shock[offset] + 0.01),
            float(common_shock[offset] - 0.01),
        ]
        for offset in range(days)
    }
    first = panel_block_bootstrap(differences, resamples=800, seed=20261220)
    second = panel_block_bootstrap(differences, resamples=800, seed=20261220)
    assert first == second
    assert first.days == days
    assert first.mean_difference > 0.0
    assert first.p_better < 0.05
    assert first.p_worse > 0.95
    assert first.ci_low < first.mean_difference < first.ci_high

    tiny = panel_block_bootstrap({739000: [0.1]})
    assert np.isnan(tiny.mean_difference)
    assert tiny.p_better == 1.0 and tiny.p_worse == 1.0


def test_var_score_checks_coverage_fz0_and_invariant_violations():
    rng = np.random.default_rng(43)
    returns = rng.normal(0.0, 0.02, size=200)
    var_values = np.full(200, 0.033)
    es_values = np.full(200, 0.042)
    violations = returns < -var_values
    clean_score, losses = var_score(
        returns, var_values, es_values, violations, level=0.95
    )
    assert clean_score.observations == 200
    assert clean_score.invariant_violations == 0
    assert clean_score.fz0_mean is not None and np.isfinite(clean_score.fz0_mean)
    assert len(losses) == 200

    broken_var = var_values.copy()
    broken_es = es_values.copy()
    broken_var[0] = 0.0
    broken_es[1] = broken_var[1] - 0.01
    broken_score, _ = var_score(returns, broken_var, broken_es, violations, level=0.95)
    assert broken_score.invariant_violations == 2


def _make_gate_datasets(
    assets: list[str], end_day: date = date(2026, 12, 19)
) -> dict[str, AssetDataset]:
    length = 740
    days = tuple(
        end_day - timedelta(days=length - 1 - index) for index in range(length)
    )
    datasets: dict[str, AssetDataset] = {}
    for asset in assets:
        series = DailySeries(
            asset,
            days,
            np.zeros(length, dtype=float),
            np.full(length, 0.001, dtype=float),
            np.full(length, 0.001, dtype=float),
        )
        datasets[asset] = AssetDataset(
            asset,
            series,
            DailyOhlcv(days, np.ones((length, 6), dtype=float)),
            series.snapshot_hash().hex(),
        )
    return datasets


def _build_gate_inputs(
    assets: list[str],
    model_name: str,
    h1_diffs: dict[str, float],
    h7_diff: float = 0.02,
    disqualified_assets: set[str] | None = None,
    holm_by_asset: dict[str, float] | None = None,
    dm_p_by_asset: dict[str, float] | None = None,
    mcs_assets: set[str] | None = None,
    var_pass_fm: dict[float, int] | None = None,
    var_pass_champ: dict[float, int] | None = None,
    fz0_worse_p: float = 0.5,
    fz0_diff: float = 0.01,
    end_day: date = date(2026, 12, 19),
):
    datasets = _make_gate_datasets(assets, end_day=end_day)
    disqualified_assets = disqualified_assets or set()
    holm_by_asset = holm_by_asset or {}
    dm_p_by_asset = dm_p_by_asset or {}
    mcs_assets = mcs_assets or set()
    var_pass_fm = var_pass_fm or {0.95: len(assets), 0.99: len(assets)}
    var_pass_champ = var_pass_champ or {0.95: len(assets), 0.99: len(assets)}

    champions = {asset: {1: "ewma", 7: "ewma"} for asset in assets}
    coin_rows: list[dict[str, object]] = []
    var_rows: list[dict[str, object]] = []
    losses_store: dict[tuple[str, int, str], dict[int, float]] = {}
    fz0_store: dict[tuple[str, float, str], dict[int, float]] = {}
    fm_paths: dict[tuple[str, int, str], ForecastSeries] = {}

    origins_h1 = np.arange(740 - 365, 740, dtype=np.int64)
    origins_h7 = np.arange(740 - 371, 740 - 6, dtype=np.int64)
    rng = np.random.default_rng(77)
    jitter = rng.normal(0.0, 0.02, size=365)

    for index, asset in enumerate(assets):
        is_disq = asset in disqualified_assets
        failed_count = 60 if is_disq else 0
        valid_h1 = origins_h1[: 365 - failed_count]
        valid_h7 = origins_h7[: 365 - failed_count]
        fm_paths[(asset, 1, model_name)] = ForecastSeries(
            valid_h1, np.full(len(valid_h1), 0.001), failed_count
        )
        fm_paths[(asset, 7, model_name)] = ForecastSeries(
            valid_h7, np.full(len(valid_h7), 0.007), failed_count
        )

        champ_h1 = {
            int(origin): 1.0 + float(jitter[pos])
            for pos, origin in enumerate(origins_h1)
        }
        diff_h1 = h1_diffs[asset]
        fm_h1 = {
            int(origin): max(0.05, 1.0 - diff_h1 + float(jitter[pos]))
            for pos, origin in enumerate(valid_h1)
        }
        losses_store[(asset, 1, "ewma")] = champ_h1
        losses_store[(asset, 1, model_name)] = fm_h1

        champ_h7 = {
            int(origin): 1.0 + float(jitter[pos])
            for pos, origin in enumerate(origins_h7)
        }
        fm_h7 = {
            int(origin): max(0.05, 1.0 - h7_diff + float(jitter[pos]))
            for pos, origin in enumerate(valid_h7)
        }
        losses_store[(asset, 7, "ewma")] = champ_h7
        losses_store[(asset, 7, model_name)] = fm_h7

        coin_rows.append(
            {
                "asset": asset,
                "horizon": 1,
                "model": model_name,
                "disqualified": is_disq,
                "failed_share": failed_count / 365.0,
                "qlike_common": float(np.mean(list(fm_h1.values()))),
                "qlike_champion_common": float(
                    np.mean([champ_h1[int(origin)] for origin in valid_h1])
                ),
                "dm_vs_champion_p_better": dm_p_by_asset.get(asset, 0.5),
                "holm_p": holm_by_asset.get(asset, 0.5),
                "in_mcs_90": asset in mcs_assets,
            }
        )
        coin_rows.append(
            {
                "asset": asset,
                "horizon": 7,
                "model": model_name,
                "disqualified": is_disq,
                "failed_share": failed_count / 365.0,
                "qlike_common": float(np.mean(list(fm_h7.values()))),
                "qlike_champion_common": float(
                    np.mean([champ_h7[int(origin)] for origin in valid_h7])
                ),
                "dm_vs_champion_p_better": 0.5,
                "holm_p": 0.5,
                "in_mcs_90": not is_disq,
            }
        )
        for level in (0.95, 0.99):
            fz0_store[(asset, level, "fhs_aci_ewma")] = {
                int(origin): -2.0 + float(jitter[pos])
                for pos, origin in enumerate(origins_h1)
            }
            fz0_store[(asset, level, f"fhs_aci_{model_name}")] = {
                int(origin): -2.0 - fz0_diff + float(jitter[pos])
                for pos, origin in enumerate(valid_h1)
            }
            var_rows.append(
                {
                    "asset": asset,
                    "level": level,
                    "var_model": "fhs_aci_ewma",
                    "is_champion": True,
                    "coverage_pass": index < var_pass_champ[level],
                }
            )
            var_rows.append(
                {
                    "asset": asset,
                    "level": level,
                    "var_model": f"fhs_aci_{model_name}",
                    "is_champion": False,
                    "coverage_pass": index < var_pass_fm[level],
                    "fz0_dm_p_worse": fz0_worse_p,
                }
            )
    return datasets, coin_rows, var_rows, losses_store, fz0_store, champions, fm_paths


def _bench(model_name: str, seconds: float = 1.5, delta_rss: int = 180_000_000) -> dict:
    return {
        "models": {
            model_name: {
                "status": "ok",
                "inference_25_seconds": seconds,
                "delta_rss_bytes": delta_rss,
            }
        }
    }


def test_gates_all_coins_vs_eligible_coins_qlike_ratio_for_kronos():
    assets = ["ALGO", "BTC", "FIL", "NEAR", "SUI", "TAO", "TRX", "UNI", "WLD", "XVS"]
    eligible = {"TAO", "TRX"}
    disqualified = set(assets) - eligible
    diffs = {asset: 0.19 if asset in eligible else -0.68 for asset in assets}
    spec = MODEL_REGISTRY["kronos_small_zs"]
    inputs = _build_gate_inputs(
        assets,
        spec.name,
        h1_diffs=diffs,
        disqualified_assets=disqualified,
        mcs_assets=eligible,
    )
    panel = build_panel([spec], assets, *inputs, _bench(spec.name, 1200.0, 300_000_000))
    entry = panel["models"][spec.name]
    horizon_one = entry["horizons"]["1"]
    assert horizon_one["usable_coins"] == 2
    assert horizon_one["panel_qlike_ratio"] < 0.90
    assert horizon_one["panel_qlike_ratio_all_coins"] > 1.40
    assert entry["within_5pct_of_champion_h1"] is False
    assert panel["gate_7d2_lora"] is False
    assert panel["q5_contamination_diagnostic_required"] is False


def test_gates_win_and_fail_scenarios_across_g1_to_g5():
    assets = ["ALGO", "BTC", "FIL", "NEAR", "SUI", "TAO", "TRX", "UNI", "WLD", "XVS"]
    spec = MODEL_REGISTRY["chronos3_tiny_zs"]
    good_benchmark = _bench(spec.name)
    win_holm = {"BTC": 0.01, "SUI": 0.02, "UNI": 0.03}
    win_dm = {"BTC": 0.001, "SUI": 0.002, "UNI": 0.003}
    all_diffs = {asset: 0.15 for asset in assets}

    inputs_coin_win = _build_gate_inputs(
        assets,
        spec.name,
        h1_diffs=all_diffs,
        holm_by_asset=win_holm,
        dm_p_by_asset=win_dm,
        mcs_assets=set(assets),
    )
    panel_coin_win = build_panel([spec], assets, *inputs_coin_win, good_benchmark)
    assert panel_coin_win["status"] == "WIN"
    assert panel_coin_win["winners"] == [spec.name]
    assert panel_coin_win["gate_7d3_integration"] is True
    assert panel_coin_win["gate_7d2_lora"] is False
    assert panel_coin_win["models"][spec.name]["g3_detail"]["coin_route"] is True

    inputs_panel_win = _build_gate_inputs(
        assets,
        spec.name,
        h1_diffs={asset: 0.12 for asset in assets},
        holm_by_asset={"BTC": 0.01},
        dm_p_by_asset=win_dm,
        mcs_assets=set(assets),
    )
    panel_route_win = build_panel([spec], assets, *inputs_panel_win, good_benchmark)
    assert panel_route_win["models"][spec.name]["g3_detail"]["coin_route"] is False
    assert panel_route_win["models"][spec.name]["g3_detail"]["panel_route"] is True
    assert panel_route_win["models"][spec.name]["verdict"] == "WIN"

    inputs_h7_worse = _build_gate_inputs(
        assets,
        spec.name,
        h1_diffs=all_diffs,
        h7_diff=-0.25,
        holm_by_asset=win_holm,
        dm_p_by_asset=win_dm,
        mcs_assets=set(assets),
    )
    panel_h7_fail = build_panel([spec], assets, *inputs_h7_worse, good_benchmark)
    assert panel_h7_fail["models"][spec.name]["gates"]["G3"] is False
    assert panel_h7_fail["status"] == "FAIL_KEEP_CLASSICAL"

    inputs_g4_cov_fail = _build_gate_inputs(
        assets,
        spec.name,
        h1_diffs=all_diffs,
        holm_by_asset=win_holm,
        dm_p_by_asset=win_dm,
        mcs_assets=set(assets),
        var_pass_fm={0.95: 7, 0.99: 10},
        var_pass_champ={0.95: 8, 0.99: 10},
    )
    panel_g4_fail = build_panel([spec], assets, *inputs_g4_cov_fail, good_benchmark)
    assert panel_g4_fail["models"][spec.name]["gates"]["G4"] is False
    assert panel_g4_fail["models"][spec.name]["verdict"] == "FAIL"

    inputs_g4_fz0_fail = _build_gate_inputs(
        assets,
        spec.name,
        h1_diffs=all_diffs,
        holm_by_asset=win_holm,
        dm_p_by_asset=win_dm,
        mcs_assets=set(assets),
        fz0_worse_p=0.001,
    )
    panel_fz0_fail = build_panel([spec], assets, *inputs_g4_fz0_fail, good_benchmark)
    assert panel_fz0_fail["models"][spec.name]["gates"]["G4"] is False

    panel_g5_fail = build_panel(
        [spec], assets, *inputs_coin_win, _bench(spec.name, 61.0, 100_000_000)
    )
    assert panel_g5_fail["models"][spec.name]["gates"]["G5"] is False
    assert panel_g5_fail["models"][spec.name]["verdict"] == "FAIL"

    inputs_precutoff = _build_gate_inputs(
        assets,
        spec.name,
        h1_diffs=all_diffs,
        holm_by_asset=win_holm,
        dm_p_by_asset=win_dm,
        mcs_assets=set(assets),
        end_day=date(2026, 2, 1),
    )
    panel_g2_fail = build_panel([spec], assets, *inputs_precutoff, good_benchmark)
    assert panel_g2_fail["models"][spec.name]["gates"]["G2"] is False


def test_gates_g5_passes_when_delta_rss_is_zero():
    assets = ["BTC", "SUI", "UNI"]
    spec = MODEL_REGISTRY["ttm_r2_zs"]
    inputs = _build_gate_inputs(
        assets,
        spec.name,
        h1_diffs={asset: 0.15 for asset in assets},
        holm_by_asset={"BTC": 0.01},
        dm_p_by_asset={"BTC": 0.001, "SUI": 0.002},
        mcs_assets=set(assets),
    )
    panel = build_panel([spec], assets, *inputs, _bench(spec.name, 0.25, 0))
    assert panel["models"][spec.name]["gates"]["G5"] is True


def test_gates_g4_fails_on_invariant_violations_and_g3_checks_h7_panel():
    assets = ["BTC", "SUI", "UNI"]
    spec = MODEL_REGISTRY["chronos3_tiny_zs"]
    benchmark = _bench(spec.name, 1.0, 100_000_000)
    inputs = _build_gate_inputs(
        assets,
        spec.name,
        h1_diffs={asset: 0.15 for asset in assets},
        holm_by_asset={"BTC": 0.01, "SUI": 0.02, "UNI": 0.03},
        dm_p_by_asset={"BTC": 0.001, "SUI": 0.002, "UNI": 0.003},
        mcs_assets=set(assets),
    )
    datasets, coin_rows, var_rows, losses_store, fz0_store, champions, fm_paths = inputs
    clean_entry = build_panel([spec], assets, *inputs, benchmark)["models"][spec.name]
    assert clean_entry["gates"]["G4"] is True
    assert clean_entry["g3_detail"]["h7_panel_valid"] is True
    assert clean_entry["g4_detail"]["0.95"]["invariant_violations"] == 0

    broken_var = [dict(row) for row in var_rows]
    for row in broken_var:
        if (
            row["var_model"] == f"fhs_aci_{spec.name}"
            and row["level"] == 0.99
            and row["asset"] == "BTC"
        ):
            row["invariant_violations"] = 2
    broken_args = (
        datasets,
        coin_rows,
        broken_var,
        losses_store,
        fz0_store,
        champions,
        fm_paths,
    )
    broken_entry = build_panel([spec], assets, *broken_args, benchmark)["models"][
        spec.name
    ]
    assert broken_entry["gates"]["G4"] is False
    assert broken_entry["g4_detail"]["0.99"]["invariant_violations"] == 2
    assert broken_entry["verdict"] == "FAIL"

    broken_h7 = dict(fm_paths)
    for asset in assets:
        broken_h7[(asset, 7, spec.name)] = ForecastSeries(
            np.array([], dtype=np.int64), np.array([]), 365
        )
    no_h7_args = (
        datasets,
        coin_rows,
        var_rows,
        losses_store,
        fz0_store,
        champions,
        broken_h7,
    )
    no_h7_entry = build_panel([spec], assets, *no_h7_args, benchmark)["models"][
        spec.name
    ]
    assert no_h7_entry["g3_detail"]["h7_panel_valid"] is False
    assert no_h7_entry["gates"]["G3"] is False


def test_gates_7d2_lora_and_q5_contamination_triggers():
    assets = ["ALGO", "BTC", "FIL", "NEAR", "SUI", "TAO", "TRX", "UNI", "WLD", "XVS"]
    kronos = MODEL_REGISTRY["kronos_small_zs"]
    benchmark = _bench(kronos.name, 200.0, 200_000_000)

    inputs_mcs = _build_gate_inputs(
        assets,
        kronos.name,
        h1_diffs={asset: -0.20 for asset in assets},
        mcs_assets={"BTC", "SUI", "ALGO"},
    )
    panel_mcs = build_panel([kronos], assets, *inputs_mcs, benchmark)
    assert panel_mcs["status"] == "FAIL_KEEP_CLASSICAL"
    assert panel_mcs["gate_7d2_lora"] is True
    assert panel_mcs["q5_contamination_diagnostic_required"] is False

    inputs_within_5pct = _build_gate_inputs(
        assets,
        kronos.name,
        h1_diffs={asset: -0.03 for asset in assets},
        mcs_assets=set(),
    )
    panel_near = build_panel([kronos], assets, *inputs_within_5pct, benchmark)
    assert panel_near["models"][kronos.name]["within_5pct_of_champion_h1"] is True
    assert panel_near["gate_7d2_lora"] is True
    assert panel_near["q5_contamination_diagnostic_required"] is True
