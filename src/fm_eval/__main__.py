import argparse
import logging
import os
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from fm_eval import FmEvalError

EXIT_OK = 0
EXIT_PARTIAL = 1
EXIT_CONFIGURATION = 2
DATABASE_VARIABLE = "ML_DATABASE_URL"

logger = logging.getLogger("fm_eval")


def _models_argument(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def _snapshot(arguments: argparse.Namespace) -> int:
    from fm_eval.data import (
        ReadOnlyMarketStore,
        build_dataset,
        is_core,
        safe_asset,
        save_snapshot,
    )

    end_day = date.fromisoformat(arguments.end_day) if arguments.end_day else None
    store = ReadOnlyMarketStore.connect(os.environ.get(DATABASE_VARIABLE, ""))
    try:
        requested = [
            safe_asset(asset.strip().upper()) for asset in arguments.asset or []
        ]
        assets = requested or store.forecast_assets()
        champions = store.active_champions()
        datasets, excluded = [], {}
        for raw in assets:
            try:
                asset = safe_asset(raw)
            except FmEvalError as error:
                excluded[raw[:20]] = str(error)
                continue
            try:
                dataset = build_dataset(asset, store.hourly_bars(asset), end_day)
            except FmEvalError as error:
                excluded[asset] = str(error)
                continue
            last_day = dataset.series.days[-1] if len(dataset.series) else None
            if end_day is not None and last_day != end_day:
                excluded[asset] = f"series ends at {last_day}, not at the end day"
            elif is_core(dataset):
                datasets.append(dataset)
            else:
                excluded[asset] = f"{len(dataset.series)} complete days"
    finally:
        store.close()
    if not datasets:
        logger.error("no asset has enough history for the snapshot")
        return EXIT_CONFIGURATION
    meta = save_snapshot(arguments.out, datasets, end_day, champions, excluded)
    for entry in meta["assets"]:
        logger.info(
            "%s %s days %s..%s",
            entry["asset"],
            entry["days"],
            entry["first_day"],
            entry["last_day"],
        )
    return EXIT_OK


def _prepare(arguments: argparse.Namespace) -> tuple[object, dict, list]:
    from fm_eval.adapters import configure_offline, configure_threads
    from fm_eval.data import load_snapshot
    from fm_eval.registry import select_models

    configure_threads(arguments.threads)
    configure_offline(arguments.offline)
    meta, datasets = load_snapshot(arguments.snapshot)
    models = select_models(arguments.tier, _models_argument(arguments.models))
    return meta, datasets, models


def _benchmark(arguments: argparse.Namespace) -> int:
    from fm_eval.benchmark import run_benchmark
    from fm_eval.report import write_benchmark_report, write_manifest

    _, datasets, models = _prepare(arguments)
    arguments.out.mkdir(parents=True, exist_ok=True)
    payload = run_benchmark(
        arguments.snapshot.resolve(),
        datasets,
        models,
        arguments.threads,
        arguments.kronos_samples,
        arguments.offline,
    )
    write_benchmark_report(arguments.out, payload)
    write_manifest(
        arguments.out,
        arguments.snapshot.name,
        "benchmark",
        _public_arguments(arguments),
        models,
    )
    failed = [
        name
        for name, entry in payload["models"].items()
        if entry.get("status") == "failed"
    ]
    for name in failed:
        logger.error(
            "%s benchmark failed: %s", name, payload["models"][name].get("reason")
        )
    return EXIT_PARTIAL if failed else EXIT_OK


def _run(arguments: argparse.Namespace) -> int:
    from fm_eval.data import safe_asset
    from fm_eval.registry import AdapterKind
    from fm_eval.report import write_manifest
    from fm_eval.runner import RunOptions, run_walk_forward

    _, datasets, models = _prepare(arguments)
    if arguments.device != "cpu":
        rejected = [
            spec.name for spec in models if spec.adapter is not AdapterKind.KRONOS
        ]
        if rejected:
            logger.error(
                "--device %s is only allowed for Kronos models, not %s",
                arguments.device,
                ", ".join(rejected),
            )
            return EXIT_CONFIGURATION
    arguments.out.mkdir(parents=True, exist_ok=True)
    write_manifest(
        arguments.out,
        arguments.snapshot.name,
        "run",
        _public_arguments(arguments),
        models,
    )
    status = run_walk_forward(
        datasets,
        arguments.out,
        RunOptions(
            models=models,
            threads=arguments.threads,
            kronos_samples=arguments.kronos_samples,
            resume=arguments.resume,
            offline=arguments.offline,
            allow_precutoff_diagnostic=arguments.allow_precutoff_diagnostic,
            device=arguments.device,
            assets=[safe_asset(asset.strip().upper()) for asset in arguments.asset]
            if arguments.asset
            else None,
            time_budget_minutes=arguments.time_budget_minutes,
        ),
    )
    failed = [
        f"{model}/{asset}"
        for model, entries in status.items()
        for asset, entry in entries.items()
        if entry.get("status") != "completed"
    ]
    return EXIT_PARTIAL if failed else EXIT_OK


def _score(arguments: argparse.Namespace) -> int:
    from fm_eval.data import load_snapshot, read_json
    from fm_eval.registry import MODEL_REGISTRY, RUN_ORDER
    from fm_eval.report import write_eval_reports, write_manifest
    from fm_eval.runner import BENCHMARK_FILE, PATHS_DIRECTORY, score_experiment

    meta, datasets = load_snapshot(arguments.snapshot)
    paths_root = arguments.run / PATHS_DIRECTORY
    models = [
        MODEL_REGISTRY[name]
        for name in RUN_ORDER
        if (paths_root / name).is_dir() and not MODEL_REGISTRY[name].parked
    ]
    benchmark_path = arguments.run / BENCHMARK_FILE
    benchmark = read_json(benchmark_path) if benchmark_path.is_file() else None
    scores = score_experiment(
        datasets, arguments.run, models, benchmark, meta.get("db_active_champions")
    )
    write_eval_reports(arguments.run, scores)
    write_manifest(arguments.run, arguments.snapshot.name, "score", {}, models)
    logger.info(
        "status %s winners %s", scores["panel"]["status"], scores["panel"]["winners"]
    )
    return EXIT_OK


def _report(arguments: argparse.Namespace) -> int:
    from fm_eval.report import write_markdown_report

    path = write_markdown_report(arguments.run)
    logger.info("wrote %s", path.name)
    return EXIT_OK


def _public_arguments(arguments: argparse.Namespace) -> dict[str, object]:
    hidden = {"handler", "snapshot", "out", "run"}
    return {key: value for key, value in vars(arguments).items() if key not in hidden}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fm-eval",
        description="Offline zero-shot evaluation of time-series foundation models for volatility and VaR/ES.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    snapshot = commands.add_parser(
        "snapshot", help="read market prices once (read-only) into a local snapshot"
    )
    snapshot.add_argument("--out", required=True, type=Path)
    snapshot.add_argument("--end-day")
    snapshot.add_argument("--asset", action="append")
    snapshot.set_defaults(handler=_snapshot)
    for name, handler, help_text in (
        ("benchmark", _benchmark, "7d.0 CPU and memory benchmark"),
        ("run", _run, "7d.1 zero-shot walk-forward"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--snapshot", required=True, type=Path)
        command.add_argument("--out", required=True, type=Path)
        command.add_argument("--tier", default="1", choices=("1", "all"))
        command.add_argument("--models")
        command.add_argument("--threads", type=int, default=4)
        command.add_argument("--offline", action="store_true")
        command.set_defaults(handler=handler)
        if name == "benchmark":
            command.add_argument("--kronos-samples", type=int, default=30)
        else:
            command.add_argument("--kronos-samples", type=int)
            command.add_argument("--resume", action="store_true")
            command.add_argument("--allow-precutoff-diagnostic", action="store_true")
            command.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
            command.add_argument("--asset", action="append")
            command.add_argument("--time-budget-minutes", type=int)
    score = commands.add_parser("score", help="score a finished walk-forward run")
    score.add_argument("--snapshot", required=True, type=Path)
    score.add_argument("--run", required=True, type=Path)
    score.set_defaults(handler=_score)
    report = commands.add_parser("report", help="write report.md for a scored run")
    report.add_argument("--run", required=True, type=Path)
    report.set_defaults(handler=_report)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stderr
    )
    if (
        getattr(arguments, "time_budget_minutes", None) is not None
        and arguments.time_budget_minutes < 1
    ):
        logger.error("--time-budget-minutes must be positive")
        return EXIT_CONFIGURATION
    if (
        getattr(arguments, "kronos_samples", None) is not None
        and arguments.kronos_samples < 1
    ):
        logger.error("--kronos-samples must be positive")
        return EXIT_CONFIGURATION
    try:
        return arguments.handler(arguments)
    except FmEvalError as error:
        logger.error("%s", error)
        return EXIT_CONFIGURATION
    except ValueError as error:
        logger.error("invalid argument: %s", error)
        return EXIT_CONFIGURATION


if __name__ == "__main__":
    sys.exit(main())
