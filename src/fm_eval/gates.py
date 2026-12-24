import math
from dataclasses import dataclass

import numpy as np

from fm_eval.data import AssetDataset
from fm_eval.registry import (
    ModelSpec,
    Pathway,
    license_gate,
    revision_gate,
    verify_post_cutoff,
)
from fm_eval.stats import SIGNIFICANCE, benjamini_hochberg, panel_block_bootstrap
from fm_eval.transforms import TEST_ORIGINS
from ml_worker.risk.evaluation import HORIZONS, MAX_FAILED_FORECAST_SHARE
from ml_worker.risk.var import LEVELS

WIN_SHARE = 0.3
NEAR_CHAMPION_MARGIN = 0.05
G5_SECONDS_TARGET = 60.0
G5_SECONDS_HARD_CAP = 120.0
G5_DELTA_RSS_BYTES = int(1.5 * 1024**3)
VERDICT_FAIL = "FAIL_KEEP_CLASSICAL"


@dataclass(frozen=True)
class ForecastSeries:
    origins: np.ndarray
    forecasts: np.ndarray
    failed: int

    @property
    def failed_share(self) -> float:
        total = len(self.origins) + self.failed
        return 1.0 if total == 0 else self.failed / total

    @property
    def disqualified(self) -> bool:
        return len(self.origins) == 0 or self.failed_share > MAX_FAILED_FORECAST_SHARE


def paired_values(
    left: dict[int, float], right: dict[int, float]
) -> tuple[list[int], np.ndarray, np.ndarray]:
    common = sorted(set(left) & set(right))
    return (
        common,
        np.array([left[origin] for origin in common]),
        np.array([right[origin] for origin in common]),
    )


def finite_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    return float(value) if np.isfinite(value) else None


def _day_differences(
    datasets: dict[str, AssetDataset],
    assets: list[str],
    store: dict,
    left_key: object,
    right_key: object,
) -> dict[int, list[float]]:
    by_day: dict[int, list[float]] = {}
    for asset in assets:
        left = store.get(left_key(asset))
        right = store.get(right_key(asset))
        if not left or not right:
            continue
        common, left_values, right_values = paired_values(left, right)
        days = datasets[asset].series.days
        for origin, difference in zip(common, left_values - right_values, strict=True):
            if np.isfinite(difference):
                by_day.setdefault(days[origin].toordinal(), []).append(
                    float(difference)
                )
    return by_day


def _number_or_inf(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return math.inf
    number = float(value)
    return number if math.isfinite(number) and number >= 0 else math.inf


def _g5(spec: ModelSpec, benchmark: dict[str, object] | None) -> tuple[bool, str]:
    if not isinstance(benchmark, dict):
        return False, "benchmark_7d0.json missing"
    name = spec.components[1] if spec.pathway is Pathway.ENSEMBLE else spec.name
    models = benchmark.get("models")
    entry = models.get(name) if isinstance(models, dict) else None
    if not isinstance(entry, dict) or entry.get("status") != "ok":
        return False, f"{name} has no successful benchmark"
    seconds = _number_or_inf(entry.get("inference_25_seconds"))
    delta = _number_or_inf(entry.get("delta_rss_bytes"))
    passed = seconds <= G5_SECONDS_TARGET and delta <= G5_DELTA_RSS_BYTES
    return (
        passed,
        f"{name}: 25 series {seconds:.1f}s, delta RSS {delta / 1024**3:.2f} GB",
    )


def build_panel(
    models: list[ModelSpec],
    assets: list[str],
    datasets: dict[str, AssetDataset],
    coin_rows: list[dict[str, object]],
    var_rows: list[dict[str, object]],
    losses_store: dict,
    fz0_store: dict,
    champions: dict[str, dict[int, str]],
    fm_paths: dict[tuple[str, int, str], ForecastSeries],
    benchmark: dict[str, object] | None,
) -> dict[str, object]:
    coins = len(assets)
    needed_wins = math.ceil(WIN_SHARE * coins) if coins else 1
    results: dict[str, object] = {}
    winners = []
    for spec in models:
        entry: dict[str, object] = {
            "pathway": spec.pathway.value,
            "tier": int(spec.tier),
        }
        horizons: dict[str, object] = {}
        for horizon in HORIZONS:
            rows = {
                row["asset"]: row
                for row in coin_rows
                if row["model"] == spec.name and row["horizon"] == horizon
            }
            p_better = [
                1.0
                if rows.get(asset, {}).get("disqualified", True)
                else float(rows[asset].get("dm_vs_champion_p_better", 1.0))
                for asset in assets
            ]
            bh = benjamini_hochberg(p_better) if assets else []
            wins = [
                asset
                for asset in assets
                if not rows.get(asset, {}).get("disqualified", True)
                and rows[asset].get("qlike_common") is not None
                and rows[asset]["qlike_common"] < rows[asset]["qlike_champion_common"]
                and float(rows[asset].get("holm_p", 1.0)) < SIGNIFICANCE
                and rows[asset].get("in_mcs_90")
            ]
            usable = [
                asset
                for asset in assets
                if not fm_paths[(asset, horizon, spec.name)].disqualified
            ]
            differences = _day_differences(
                datasets,
                usable,
                losses_store,
                lambda asset, horizon=horizon: (
                    asset,
                    horizon,
                    champions[asset][horizon],
                ),
                lambda asset, horizon=horizon, name=spec.name: (asset, horizon, name),
            )
            bootstrap = panel_block_bootstrap(differences)
            fm_means = [
                rows[asset]["qlike_common"]
                for asset in usable
                if rows[asset].get("qlike_common") is not None
            ]
            champion_means = [
                rows[asset]["qlike_champion_common"]
                for asset in usable
                if rows[asset].get("qlike_common") is not None
            ]
            ratio = (
                float(np.mean(fm_means) / np.mean(champion_means)) if fm_means else None
            )
            scored = [
                asset
                for asset in assets
                if rows.get(asset, {}).get("qlike_common") is not None
            ]
            ratio_all = (
                float(
                    np.mean([rows[asset]["qlike_common"] for asset in scored])
                    / np.mean(
                        [rows[asset]["qlike_champion_common"] for asset in scored]
                    )
                )
                if len(scored) == coins and coins
                else None
            )
            horizons[str(horizon)] = {
                "coins": coins,
                "usable_coins": len(usable),
                "significant_wins": wins,
                "bh_q": dict(zip(assets, bh, strict=True)),
                "bh_coins": [
                    asset
                    for asset, value in zip(assets, bh, strict=True)
                    if value < SIGNIFICANCE
                ],
                "in_mcs_coins": [
                    asset for asset in assets if rows.get(asset, {}).get("in_mcs_90")
                ],
                "panel_qlike_diff": finite_or_none(bootstrap.mean_difference),
                "panel_boot_p": bootstrap.p_better,
                "panel_boot_p_worse": bootstrap.p_worse,
                "panel_boot_ci_95": [
                    finite_or_none(bootstrap.ci_low),
                    finite_or_none(bootstrap.ci_high),
                ],
                "panel_days": bootstrap.days,
                "panel_qlike_ratio": ratio,
                "panel_qlike_ratio_all_coins": ratio_all,
            }
        one, seven = horizons["1"], horizons["7"]
        g3_coins = len(one["significant_wins"]) >= needed_wins
        g3_panel = (
            (one["panel_qlike_diff"] or 0.0) > 0
            and one["panel_boot_p"] < SIGNIFICANCE
            and len(one["bh_coins"]) >= 2
        )
        seven_valid = seven["usable_coins"] > 0 and seven["panel_days"] >= 2
        g3 = (
            (g3_coins or g3_panel)
            and seven_valid
            and seven["panel_boot_p_worse"] >= SIGNIFICANCE
        )
        g4, g4_detail = _g4(
            spec,
            assets,
            datasets,
            var_rows,
            fz0_store,
            champions,
            coin_rows,
            one,
            g3_coins,
        )
        first_days = [
            datasets[asset].series.days[len(datasets[asset].series) - TEST_ORIGINS]
            for asset in assets
        ]
        g1 = license_gate(spec)
        g2 = revision_gate(spec) and all(
            verify_post_cutoff(spec, day) for day in first_days
        )
        g5, g5_detail = _g5(spec, benchmark)
        gates = {"G1": g1, "G2": g2, "G3": g3, "G4": g4, "G5": g5}
        entry.update(
            {
                "horizons": horizons,
                "required_wins": needed_wins,
                "gates": gates,
                "g3_detail": {
                    "coin_route": g3_coins,
                    "panel_route": g3_panel,
                    "h7_panel_valid": seven_valid,
                },
                "g4_detail": g4_detail,
                "g5_detail": g5_detail,
                "verdict": "WIN" if all(gates.values()) else "FAIL",
            }
        )
        ratio = one["panel_qlike_ratio_all_coins"]
        entry["within_5pct_of_champion_h1"] = (
            ratio is not None and ratio <= 1.0 + NEAR_CHAMPION_MARGIN
        )
        entry["in_mcs_share_h1"] = len(one["in_mcs_coins"]) / coins if coins else 0.0
        if all(gates.values()):
            winners.append(spec.name)
        results[spec.name] = entry
    kronos = {
        name: entry for name, entry in results.items() if name.startswith("kronos")
    }
    lora_gate = (not winners) and any(
        entry["in_mcs_share_h1"] >= WIN_SHARE or entry["within_5pct_of_champion_h1"]
        for entry in kronos.values()
    )
    contamination_needed = any(
        entry["verdict"] == "WIN" or entry["within_5pct_of_champion_h1"]
        for entry in kronos.values()
    )
    return {
        "assets": assets,
        "champions": {
            asset: {str(h): name for h, name in values.items()}
            for asset, values in champions.items()
        },
        "models": results,
        "winners": winners,
        "status": "WIN" if winners else VERDICT_FAIL,
        "gate_7d2_lora": lora_gate,
        "gate_7d3_integration": bool(winners),
        "q5_contamination_diagnostic_required": contamination_needed,
    }


def _g4(
    spec: ModelSpec,
    assets: list[str],
    datasets: dict[str, AssetDataset],
    var_rows: list[dict[str, object]],
    fz0_store: dict,
    champions: dict[str, dict[int, str]],
    coin_rows: list[dict[str, object]],
    one: dict[str, object],
    coin_route: bool,
) -> tuple[bool, dict[str, object]]:
    name = f"fhs_aci_{spec.name}"
    detail: dict[str, object] = {}
    passed = True
    for level in LEVELS:
        own = [
            row
            for row in var_rows
            if row["var_model"] == name and row["level"] == level
        ]
        champion = [
            row for row in var_rows if row["is_champion"] and row["level"] == level
        ]
        own_pass = sum(1 for row in own if row["coverage_pass"])
        champion_pass = sum(1 for row in champion if row["coverage_pass"])
        worse = [float(row.get("fz0_dm_p_worse", 1.0)) for row in own]
        bh_worse = benjamini_hochberg(worse) if worse else []
        differences = _day_differences(
            datasets,
            [row["asset"] for row in own],
            fz0_store,
            lambda asset, level=level: (asset, level, f"fhs_aci_{champions[asset][1]}"),
            lambda asset, level=level: (asset, level, name),
        )
        bootstrap = panel_block_bootstrap(differences)
        invariant_breaks = sum(int(row.get("invariant_violations") or 0) for row in own)
        level_ok = (
            len(own) > 0
            and own_pass >= champion_pass
            and all(value >= SIGNIFICANCE for value in bh_worse)
            and bootstrap.p_worse >= SIGNIFICANCE
            and invariant_breaks == 0
        )
        detail[str(level)] = {
            "coins_scored": len(own),
            "invariant_violations": invariant_breaks,
            "coverage_pass": own_pass,
            "champion_coverage_pass": champion_pass,
            "fz0_worse_coins_bh": [
                row["asset"]
                for row, value in zip(own, bh_worse, strict=True)
                if value < SIGNIFICANCE
            ],
            "panel_fz0_diff": finite_or_none(bootstrap.mean_difference),
            "panel_fz0_p_worse": bootstrap.p_worse,
        }
        passed = passed and level_ok
    won = (
        list(one["significant_wins"])
        if coin_route
        else [
            row["asset"]
            for row in coin_rows
            if row["model"] == spec.name
            and row["horizon"] == 1
            and row.get("qlike_common") is not None
            and row["qlike_common"] < row["qlike_champion_common"]
        ]
    )
    failed_ok = all(
        float(row["failed_share"]) <= MAX_FAILED_FORECAST_SHARE
        for row in coin_rows
        if row["model"] == spec.name and row["horizon"] == 1 and row["asset"] in won
    )
    detail["won_coins"] = won
    detail["failed_share_ok"] = failed_ok
    return passed and failed_ok, detail
