from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fm_eval.data import AssetDataset, asset_file, load_arrays
from fm_eval.gates import ForecastSeries, build_panel, paired_values
from fm_eval.registry import (
    MODEL_REGISTRY,
    ModelSpec,
    Pathway,
)
from fm_eval.stats import (
    FZ0_DM_LAG,
    dm_hln_one_sided,
    holm_bonferroni,
    mincer_zarnowitz_hac,
    model_confidence_set,
    qlike,
    secondary_errors,
    var_score,
)
from fm_eval.transforms import TEST_ORIGINS
from ml_worker.risk.evaluation import HORIZONS
from ml_worker.risk.series import future_sum
from ml_worker.risk.var import LEVELS

PATHS_DIRECTORY = "paths"
CLASSICAL_DIRECTORY = "classical"
CLASSICAL_MODELS = ("ewma", "garch11_t", "har_rv", "lightgbm_har")
MZ_LAGS = {1: 5, 7: 10}
MIN_MCS_OBSERVATIONS = 30


@dataclass(frozen=True)
class VarPath:
    origins: np.ndarray
    value_at_risk: np.ndarray
    expected_shortfall: np.ndarray
    violations: np.ndarray


def _path(arrays: dict[str, np.ndarray], prefix: str) -> ForecastSeries | None:
    if f"{prefix}_origins" not in arrays:
        return None
    return ForecastSeries(
        np.asarray(arrays[f"{prefix}_origins"], dtype=np.int64),
        np.asarray(arrays[f"{prefix}_forecasts"], dtype=float),
        int(arrays[f"{prefix}_failed"]),
    )


def _var_path(arrays: dict[str, np.ndarray], tag: str) -> VarPath | None:
    if f"{tag}_origins" not in arrays:
        return None
    return VarPath(
        np.asarray(arrays[f"{tag}_origins"], dtype=np.int64),
        np.asarray(arrays[f"{tag}_var"], dtype=float),
        np.asarray(arrays[f"{tag}_es"], dtype=float),
        np.asarray(arrays[f"{tag}_violations"], dtype=bool),
    )


def _realized(dataset: AssetDataset, origins: np.ndarray, horizon: int) -> np.ndarray:
    values = dataset.series.realized_variance
    return np.array([future_sum(values, int(origin), horizon) for origin in origins])


def _losses(
    dataset: AssetDataset, path: ForecastSeries, horizon: int
) -> dict[int, float]:
    losses = qlike(_realized(dataset, path.origins, horizon), path.forecasts)
    return {
        int(origin): float(loss)
        for origin, loss in zip(path.origins, losses, strict=True)
    }


def _model_row(
    dataset: AssetDataset,
    horizon: int,
    name: str,
    kind: str,
    path: ForecastSeries,
    losses: dict[int, float],
    reference: dict[str, dict[int, float]],
    champion: str,
) -> dict[str, object]:
    row: dict[str, object] = {
        "asset": dataset.asset,
        "horizon": horizon,
        "model": name,
        "kind": kind,
        "is_champion": name == champion,
        "valid": len(path.origins),
        "failed": path.failed,
        "failed_share": round(path.failed_share, 6),
        "disqualified": path.disqualified,
    }
    if not losses:
        return row
    realized = _realized(dataset, path.origins, horizon)
    mse, mse_log = secondary_errors(realized, path.forecasts)
    mz = mincer_zarnowitz_hac(realized, path.forecasts, MZ_LAGS[horizon])
    row.update(
        {
            "qlike": float(np.mean(list(losses.values()))),
            "mse": mse,
            "mse_log": mse_log,
            "mz_alpha": mz.alpha,
            "mz_beta": mz.beta,
            "mz_wald": mz.wald_stat,
            "mz_wald_p": mz.wald_p,
            "mean_vol": float(np.mean(np.sqrt(path.forecasts))),
        }
    )
    for label, comparator in (
        ("champion", champion),
        ("har", "har_rv"),
        ("ewma", "ewma"),
    ):
        other = reference.get(comparator)
        if other is None or comparator == name:
            continue
        common, comparator_losses, own_losses = paired_values(other, losses)
        if not common:
            continue
        result = dm_hln_one_sided(comparator_losses, own_losses, horizon)
        row[f"dm_vs_{label}_stat"] = result.statistic
        row[f"dm_vs_{label}_p_better"] = result.p_better
        row[f"dm_vs_{label}_p_worse"] = result.p_worse
        if label == "champion":
            comparator_mean = float(comparator_losses.mean())
            own_mean = float(own_losses.mean())
            row["qlike_common"] = own_mean
            row["qlike_champion_common"] = comparator_mean
            row["qlike_skill"] = (
                1.0 - own_mean / comparator_mean if comparator_mean > 0 else None
            )
            row["common_days"] = len(common)
    return row


def _load_foundation(
    run_directory: Path, spec: ModelSpec, asset: str
) -> dict[str, np.ndarray] | None:
    path = asset_file(run_directory / PATHS_DIRECTORY / spec.name, asset)
    return load_arrays(path) if path.is_file() else None


def score_experiment(
    datasets: dict[str, AssetDataset],
    run_directory: Path,
    models: list[ModelSpec],
    benchmark: dict[str, object] | None,
    db_champions: dict[str, object] | None = None,
) -> dict[str, object]:
    coin_rows: list[dict[str, object]] = []
    var_rows: list[dict[str, object]] = []
    losses_store: dict[tuple[str, int, str], dict[int, float]] = {}
    fz0_store: dict[tuple[str, float, str], dict[int, float]] = {}
    champions: dict[str, dict[int, str]] = {}
    warnings: list[str] = []
    fm_paths: dict[tuple[str, int, str], ForecastSeries] = {}
    scored_assets: list[str] = []
    for asset in sorted(datasets):
        dataset = datasets[asset]
        classical_file = asset_file(
            run_directory / PATHS_DIRECTORY / CLASSICAL_DIRECTORY, asset
        )
        if not classical_file.is_file():
            warnings.append(f"{asset}: classical comparators missing, asset skipped")
            continue
        scored_assets.append(asset)
        classical = load_arrays(classical_file)
        foundation = {
            spec.name: _load_foundation(run_directory, spec, asset) for spec in models
        }
        champions[asset] = {}
        for horizon in HORIZONS:
            champion = str(classical[f"champion_h{horizon}"])
            champions[asset][horizon] = champion
            db_model = None
            if isinstance(db_champions, dict):
                db_model = (
                    db_champions.get(asset, {}).get(str(horizon), {}).get("model")
                )
            if db_model is not None and db_model != champion:
                warnings.append(
                    f"{asset} h={horizon}: DB champion {db_model} differs from recomputed {champion}"
                )
            paths: dict[str, tuple[str, ForecastSeries]] = {}
            for name in CLASSICAL_MODELS:
                path = _path(classical, f"{name}_h{horizon}")
                if path is not None:
                    paths[name] = ("classical", path)
            for spec in models:
                arrays = foundation[spec.name]
                path = None if arrays is None else _path(arrays, f"h{horizon}")
                if path is None:
                    path = ForecastSeries(
                        np.array([], dtype=np.int64), np.array([]), TEST_ORIGINS - 6
                    )
                paths[spec.name] = ("foundation", path)
                fm_paths[(asset, horizon, spec.name)] = path
            reference = {
                name: _losses(dataset, path, horizon)
                for name, (_, path) in paths.items()
                if len(path.origins) and not path.disqualified
            }
            rows = []
            for name, (kind, path) in paths.items():
                losses = _losses(dataset, path, horizon) if len(path.origins) else {}
                losses_store[(asset, horizon, name)] = losses
                row = _model_row(
                    dataset, horizon, name, kind, path, losses, reference, champion
                )
                spec = MODEL_REGISTRY.get(name)
                arrays = foundation.get(name)
                if spec is not None and arrays is not None:
                    for diagnostic in ("qint", "park"):
                        diagnostic_path = _path(arrays, f"{diagnostic}_h{horizon}")
                        if diagnostic_path is not None and len(diagnostic_path.origins):
                            values = _losses(dataset, diagnostic_path, horizon)
                            row[f"diagnostic_{diagnostic}_qlike"] = float(
                                np.mean(list(values.values()))
                            )
                rows.append(row)
            fm_names = [spec.name for spec in models]
            p_values = [
                1.0
                if paths[name][1].disqualified
                else float(
                    next(row for row in rows if row["model"] == name).get(
                        "dm_vs_champion_p_better", 1.0
                    )
                )
                for name in fm_names
            ]
            holm = holm_bonferroni(p_values) if fm_names else []
            for name, adjusted in zip(fm_names, holm, strict=True):
                next(row for row in rows if row["model"] == name)["holm_p"] = adjusted
            eligible = [
                name
                for name, (_, path) in paths.items()
                if len(path.origins) and not path.disqualified
            ]
            if len(eligible) >= 2:
                common = sorted(
                    set.intersection(*(set(reference[name]) for name in eligible))
                )
                if len(common) >= MIN_MCS_OBSERVATIONS:
                    matrix = np.column_stack(
                        [
                            [reference[name][origin] for origin in common]
                            for name in eligible
                        ]
                    )
                    try:
                        mcs = model_confidence_set(matrix, eligible)
                    except ValueError as error:
                        warnings.append(f"{asset} h={horizon}: MCS skipped ({error})")
                        mcs = None
                    for name, p_value, rank, included in zip(
                        *(
                            (mcs.models, mcs.p_values, mcs.ranks, mcs.included)
                            if mcs is not None
                            else ((), (), (), ())
                        ),
                        strict=True,
                    ):
                        row = next(row for row in rows if row["model"] == name)
                        row.update(
                            {
                                "mcs_p": p_value,
                                "mcs_rank": rank,
                                "in_mcs_90": included,
                                "mcs_days": len(common),
                            }
                        )
            for row in rows:
                row.setdefault("in_mcs_90", False)
            coin_rows.extend(rows)
        var_rows.extend(
            _var_rows(
                dataset, classical, foundation, models, champions[asset][1], fz0_store
            )
        )
    panel = build_panel(
        models,
        scored_assets,
        datasets,
        coin_rows,
        var_rows,
        losses_store,
        fz0_store,
        champions,
        fm_paths,
        benchmark,
    )
    panel["warnings"] = warnings
    return {"coin": coin_rows, "var": var_rows, "panel": panel}


def _var_rows(
    dataset: AssetDataset,
    classical: dict[str, np.ndarray],
    foundation: dict[str, dict[str, np.ndarray] | None],
    models: list[ModelSpec],
    champion: str,
    fz0_store: dict[tuple[str, float, str], dict[int, float]],
) -> list[dict[str, object]]:
    returns = dataset.series.returns
    candidates: list[tuple[str, str, str, dict[str, np.ndarray]]] = [
        (f"fhs_aci_{champion}", "champion", "fhs", classical)
    ]
    for spec in models:
        arrays = foundation.get(spec.name)
        if arrays is None:
            continue
        candidates.append((f"fhs_aci_{spec.name}", spec.name, "fhs", arrays))
        if spec.pathway is Pathway.RETURN_QUANTILES:
            candidates.append(
                (f"q_aci_{spec.name.replace('_ret', '')}", spec.name, "q", arrays)
            )
    rows = []
    for var_model, source, prefix, arrays in candidates:
        level_paths = {
            level: _var_path(arrays, f"{prefix}{round(level * 100)}")
            for level in LEVELS
        }
        crossing = _crossing_days(level_paths)
        for level, path in level_paths.items():
            if path is None or len(path.origins) < 2:
                continue
            score, losses = var_score(
                returns[path.origins],
                path.value_at_risk,
                path.expected_shortfall,
                path.violations,
                level,
            )
            fz0_store[(dataset.asset, level, var_model)] = {
                int(origin): float(loss)
                for origin, loss in zip(path.origins, losses, strict=True)
            }
            row: dict[str, object] = {
                "asset": dataset.asset,
                "level": level,
                "var_model": var_model,
                "source_model": source,
                "is_champion": source == "champion",
                "observations": score.observations,
                "violations": score.violations,
                "violation_rate": score.violation_rate,
                "expected_rate": round(1.0 - level, 6),
                "kupiec_p": score.kupiec_p,
                "christoffersen_p": score.christoffersen_p,
                "conditional_p": score.conditional_p,
                "coverage_pass": score.passes,
                "fz0_mean": score.fz0_mean,
                "invariant_violations": score.invariant_violations,
                "var_crossing_days": crossing,
                "mean_var": float(np.mean(path.value_at_risk)),
                "mean_es": float(np.mean(path.expected_shortfall)),
            }
            rows.append(row)
    for row in rows:
        if row["is_champion"]:
            continue
        champion_losses = fz0_store.get(
            (dataset.asset, float(row["level"]), f"fhs_aci_{champion}")
        )
        own = fz0_store.get((dataset.asset, float(row["level"]), str(row["var_model"])))
        if not champion_losses or not own:
            continue
        common, champion_values, own_values = paired_values(champion_losses, own)
        result = dm_hln_one_sided(champion_values, own_values, 1, FZ0_DM_LAG)
        row["fz0_dm_p_better"] = result.p_better
        row["fz0_dm_p_worse"] = result.p_worse
        row["fz0_common_days"] = len(common)
    return rows


def _crossing_days(level_paths: dict[float, VarPath | None]) -> int | None:
    low, high = level_paths.get(0.95), level_paths.get(0.99)
    if low is None or high is None:
        return None
    low_map = {
        int(origin): (var, es)
        for origin, var, es in zip(
            low.origins, low.value_at_risk, low.expected_shortfall, strict=True
        )
    }
    count = 0
    for origin, var, es in zip(
        high.origins, high.value_at_risk, high.expected_shortfall, strict=True
    ):
        pair = low_map.get(int(origin))
        if pair is not None and (pair[0] > var or pair[1] > es):
            count += 1
    return count
