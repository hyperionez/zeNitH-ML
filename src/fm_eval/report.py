import csv
import io
import os
import platform
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import numpy as np

from fm_eval import FM_EVAL_VERSION
from fm_eval.data import read_json, write_json
from fm_eval.registry import MODEL_REGISTRY, ModelSpec

MANIFEST_FILE = "manifest.json"
BENCHMARK_FILE = "benchmark_7d0.json"
REPORT_FILE = "report.md"
PACKAGES = (
    "numpy",
    "scipy",
    "torch",
    "transformers",
    "chronos-forecasting",
    "granite-tsfm",
    "toto-2",
    "huggingface-hub",
    "scikit-learn",
    "arch",
    "lightgbm",
    "psutil",
)
GIGABYTE = 1024**3


def json_ready(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [json_ready(item) for item in value]
    if isinstance(value, bool | str) or value is None:
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        return float(value) if np.isfinite(value) else None
    return str(value)


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _hardware() -> dict[str, object]:
    total = None
    try:
        import psutil

        total = round(psutil.virtual_memory().total / GIGABYTE, 1)
    except ImportError:
        pass
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "memory_gb": total,
        "python": sys.version.split()[0],
    }


def _registry_entry(spec: ModelSpec) -> dict[str, object]:
    return {
        "pathway": spec.pathway.value,
        "tier": int(spec.tier),
        "hf_repository": spec.hf_repository,
        "hf_revision": spec.hf_revision,
        "tokenizer_repository": spec.tokenizer_repository,
        "tokenizer_revision": spec.tokenizer_revision,
        "code_repository": spec.code_repository,
        "code_revision": spec.code_revision,
        "weights_license": spec.weights_license,
        "code_license": spec.code_license,
        "cutoff_date": None
        if spec.cutoff_date is None
        else spec.cutoff_date.isoformat(),
        "context_length": spec.context_length,
        "batch_size": spec.batch_size,
        "max_minutes": spec.max_minutes,
        "parked": spec.parked,
    }


def write_manifest(
    run_directory: Path,
    snapshot_name: str,
    command: str,
    arguments: dict[str, object],
    models: list[ModelSpec],
) -> None:
    path = run_directory / MANIFEST_FILE
    manifest = read_json(path) if path.is_file() else {}
    if not isinstance(manifest, dict):
        manifest = {}
    manifest.update(
        {
            "fm_eval_version": FM_EVAL_VERSION,
            "run_id": run_directory.name,
            "snapshot": snapshot_name,
            "updated_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
            "hardware": _hardware(),
            "packages": _package_versions(),
            "registry": {
                name: _registry_entry(spec) for name, spec in MODEL_REGISTRY.items()
            },
        }
    )
    commands = manifest.setdefault("commands", {})
    commands[command] = {
        "arguments": json_ready(arguments),
        "models": [spec.name for spec in models],
    }
    write_json(path, json_ready(manifest))


def write_benchmark_report(run_directory: Path, payload: dict[str, object]) -> None:
    write_json(run_directory / BENCHMARK_FILE, json_ready(payload))


def _csv_text(rows: list[dict[str, object]]) -> str:
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: _csv_value(row.get(key)) for key in columns})
    return buffer.getvalue()


def _csv_value(value: object) -> object:
    ready = json_ready(value)
    if isinstance(ready, list | dict):
        return str(ready)
    return "" if ready is None else ready


def write_eval_reports(run_directory: Path, scores: dict[str, object]) -> None:
    coin = json_ready(scores["coin"])
    var = json_ready(scores["var"])
    panel = json_ready(scores["panel"])
    write_json(run_directory / "scores_coin.json", coin)
    write_json(run_directory / "scores_var.json", var)
    write_json(run_directory / "scores_panel.json", panel)
    (run_directory / "scores_coin.csv").write_text(_csv_text(coin), encoding="utf-8")
    (run_directory / "scores_var.csv").write_text(_csv_text(var), encoding="utf-8")


def _number(value: object, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "ya" if value else "tidak"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _benchmark_section(benchmark: dict[str, object] | None) -> list[str]:
    lines = ["## 7d.0 Benchmark CPU", ""]
    if not isinstance(benchmark, dict):
        return lines + ["Belum ada `benchmark_7d0.json`.", ""]
    lines += [
        f"Thread: {benchmark.get('threads')}, sampel Kronos saat ukur: {benchmark.get('kronos_samples_measured')}.",
        "",
        "| Model | Status | Muat (dtk) | 25 seri (dtk) | Puncak RSS (GB) | Delta RSS (GB) | Estimasi 7d.1 (menit) | G5 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, entry in benchmark.get("models", {}).items():
        estimate = entry.get("estimated_walk_forward_minutes")
        if isinstance(estimate, dict):
            estimate_text = ", ".join(
                f"M={key}: {_number(value, 1)}" for key, value in estimate.items()
            )
        else:
            estimate_text = _number(estimate, 1)
        peak = entry.get("peak_rss_bytes")
        delta = entry.get("delta_rss_bytes")
        lines.append(
            f"| `{name}` | {entry.get('status')} | {_number(entry.get('load_seconds'), 1)} | "
            f"{_number(entry.get('inference_25_seconds'), 2)} | "
            f"{_number(None if peak is None else peak / GIGABYTE, 2)} | "
            f"{_number(None if delta is None else delta / GIGABYTE, 2)} | {estimate_text} | "
            f"{_number(entry.get('g5_pass'))} |"
        )
    plan = benchmark.get("kronos_plan", {})
    lines += ["", f"Rencana Kronos (Q4): {plan}", ""]
    return lines


def write_markdown_report(run_directory: Path) -> Path:
    benchmark = (
        read_json(run_directory / BENCHMARK_FILE)
        if (run_directory / BENCHMARK_FILE).is_file()
        else None
    )
    panel_path = run_directory / "scores_panel.json"
    panel = read_json(panel_path) if panel_path.is_file() else None
    coin = (
        read_json(run_directory / "scores_coin.json")
        if (run_directory / "scores_coin.json").is_file()
        else []
    )
    var = (
        read_json(run_directory / "scores_var.json")
        if (run_directory / "scores_var.json").is_file()
        else []
    )
    lines = [
        f"# Laporan eksperimen 7d ({run_directory.name})",
        "",
        "Hanya harga pasar publik. Tanpa data portofolio, saldo, maupun kredensial.",
        "",
    ]
    lines += _benchmark_section(benchmark)
    if isinstance(panel, dict):
        lines += [
            "## 7d.1 Verdict",
            "",
            f"Status: **{panel.get('status')}**. Pemenang: {panel.get('winners') or 'tidak ada'}.",
            f"Gerbang 7d.2 (LoRA): {_number(panel.get('gate_7d2_lora'))}. Gerbang 7d.3: {_number(panel.get('gate_7d3_integration'))}.",
            f"Diagnostik kontaminasi Q5 diperlukan: {_number(panel.get('q5_contamination_diagnostic_required'))}.",
            "",
            "| Model | G1 | G2 | G3 | G4 | G5 | Menang koin h=1 | Rasio QLIKE panel h=1 (koin layak / semua koin) | panel p (h=1) | panel p memburuk (h=7) | MCS h=1 |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for name, entry in panel.get("models", {}).items():
            gates = entry.get("gates", {})
            one = entry.get("horizons", {}).get("1", {})
            seven = entry.get("horizons", {}).get("7", {})
            lines.append(
                f"| `{name}` | {_number(gates.get('G1'))} | {_number(gates.get('G2'))} | {_number(gates.get('G3'))} | "
                f"{_number(gates.get('G4'))} | {_number(gates.get('G5'))} | {len(one.get('significant_wins', []))}/{one.get('coins')} | "
                f"{_number(one.get('panel_qlike_ratio'))} / {_number(one.get('panel_qlike_ratio_all_coins'))} | {_number(one.get('panel_boot_p'))} | "
                f"{_number(seven.get('panel_boot_p_worse'))} | {len(one.get('in_mcs_coins', []))} |"
            )
        lines += [
            "",
            "Juara klasik per koin (dihitung ulang): " + str(panel.get("champions")),
            "",
        ]
        for warning in panel.get("warnings", []):
            lines.append(f"- Peringatan: {warning}")
        lines.append("")
    for horizon in (1, 7):
        rows = [row for row in coin if row.get("horizon") == horizon]
        if not rows:
            continue
        lines += [
            f"## QLIKE per koin h={horizon}",
            "",
            "| Koin | Model | QLIKE | Skill vs juara | DM p lebih baik | Holm p | MCS | Gagal |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for row in rows:
            lines.append(
                f"| {row['asset']} | `{row['model']}`{' (juara)' if row.get('is_champion') else ''} | {_number(row.get('qlike'))} | "
                f"{_number(row.get('qlike_skill'))} | {_number(row.get('dm_vs_champion_p_better'))} | {_number(row.get('holm_p'))} | "
                f"{_number(row.get('in_mcs_90'))} | {row.get('failed')} |"
            )
        lines.append("")
    if var:
        lines += [
            "## VaR/ES",
            "",
            "| Koin | Level | Model VaR | Pelanggaran | Kupiec p | Christoffersen p | Lulus | FZ0 | FZ0 p memburuk |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for row in var:
            lines.append(
                f"| {row['asset']} | {row['level']} | `{row['var_model']}` | {row['violations']}/{row['observations']} | "
                f"{_number(row.get('kupiec_p'))} | {_number(row.get('christoffersen_p'))} | {_number(row.get('coverage_pass'))} | "
                f"{_number(row.get('fz0_mean'))} | {_number(row.get('fz0_dm_p_worse'))} |"
            )
        lines.append("")
    path = run_directory / REPORT_FILE
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
