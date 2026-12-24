import ast
import json
import math
import os
import re
import subprocess
import sys
import tomllib
import types
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from typing import ClassVar

import numpy as np
import psycopg
import pytest

from fm_eval import FmEvalError
from fm_eval import __main__ as fm_eval_cli
from fm_eval import _bench_worker as bench_worker
from fm_eval.adapters import (
    KRONOS_REPO_ENVIRONMENT,
    Chronos3Adapter,
    Toto2Adapter,
    TtmR2Adapter,
    load_adapter,
    verify_kronos_repository,
)
from fm_eval.data import (
    ALLOWED_QUERIES,
    READ_ONLY_OPTIONS,
    AssetDataset,
    ChampionRecord,
    DailyOhlcv,
    ReadOnlyMarketStore,
    asset_file,
    load_arrays,
    load_snapshot,
    safe_asset,
    save_arrays,
    save_snapshot,
    write_json,
)
from fm_eval.gates import ForecastSeries, _g5, build_panel
from fm_eval.registry import (
    ALLOWED_LICENSES,
    CONTAMINATION_MARGIN,
    KRONOS_CODE_REVISION,
    MODEL_NAME_PATTERN,
    MODEL_REGISTRY,
    REVISION_PATTERN,
    AdapterKind,
    ModelSpec,
    license_gate,
    revision_gate,
    select_models,
    validate_spec,
    verify_post_cutoff,
)
from fm_eval.report import (
    write_benchmark_report,
    write_eval_reports,
    write_manifest,
    write_markdown_report,
)
from fm_eval.runner import RunOptions, run_walk_forward
from fm_eval.stats import model_confidence_set as fm_model_confidence_set
from fm_eval.transforms import (
    TEST_ORIGINS,
    direct_var_es,
    duan_smearing_variances,
    horizon_paths,
    kronos_path_variances,
)
from ml_worker.risk.series import DailySeries

REPO_ROOT = Path(__file__).resolve().parents[1]
FM_EVAL_ROOT = REPO_ROOT / "src" / "fm_eval"
DOCKERFILE_PATH = REPO_ROOT / "Dockerfile"
FORECAST_PATH = REPO_ROOT / "src" / "ml_worker" / "risk" / "forecast.py"
UV_LOCK_PATH = REPO_ROOT / "uv.lock"
CANARY_DB_SECRET = "CANARY_FM_EVAL_SECRET_PASSWORD_9911"
CANARY_DB_URL = f"postgresql://ledger_ml:{CANARY_DB_SECRET}@127.0.0.1:1/ledger"


def build_synthetic_dataset(
    asset: str = "AAA",
    days_count: int = 750,
    end_day: date = date(2026, 12, 19),
    seed: int = 101,
) -> AssetDataset:
    generator = np.random.default_rng(seed)
    start_day = end_day - timedelta(days=days_count - 1)
    days = tuple(start_day + timedelta(days=offset) for offset in range(days_count))
    returns = generator.normal(0.0, 0.02, size=days_count)
    realized = np.maximum(generator.gamma(2.0, 0.0002, size=days_count), 1e-6)
    range_var = np.maximum(
        realized * generator.uniform(0.7, 1.3, size=days_count), 1e-6
    )
    closes = 100.0 * np.exp(np.cumsum(returns))
    opens = np.concatenate([[100.0], closes[:-1]])
    highs = np.maximum(opens, closes) * 1.01
    lows = np.minimum(opens, closes) * 0.99
    volumes = generator.uniform(100.0, 500.0, size=days_count)
    amounts = volumes * ((opens + highs + lows + closes) / 4.0)
    ohlcva = np.column_stack([opens, highs, lows, closes, volumes, amounts])
    series = DailySeries(asset, days, returns, realized, range_var)
    return AssetDataset(
        asset, series, DailyOhlcv(days, ohlcva), series.snapshot_hash().hex()
    )


def test_registry_enforces_permissive_licenses_pinned_revisions_and_model_names() -> (
    None
):
    assert len(MODEL_REGISTRY) >= 9
    for name, spec in MODEL_REGISTRY.items():
        assert name == spec.name
        assert MODEL_NAME_PATTERN.fullmatch(spec.name) is not None
        assert spec.weights_license in ALLOWED_LICENSES
        assert spec.code_license in ALLOWED_LICENSES
        assert license_gate(spec) is True
        assert revision_gate(spec) is True
        for revision in spec.revisions():
            assert REVISION_PATTERN.fullmatch(revision) is not None
        validate_spec(spec)

    baseline = MODEL_REGISTRY["chronos3_tiny_zs"]

    for bad_license in ("CC-BY-NC-4.0", "GPL-3.0", "Proprietary", "", "Apache-2.0 "):
        bad_weights = replace(baseline, weights_license=bad_license)
        bad_code = replace(baseline, code_license=bad_license)
        assert license_gate(bad_weights) is False
        assert license_gate(bad_code) is False
        with pytest.raises(FmEvalError):
            validate_spec(bad_weights)
        with pytest.raises(FmEvalError):
            validate_spec(bad_code)

    for bad_revision in (
        "main",
        "v3.0",
        "",
        "54F1CE6F9B179E4D276C025BA91CCB17C93DF235",
        "54f1ce6f9b179e4d276c025ba91ccb17c93df23",
        "54f1ce6f9b179e4d276c025ba91ccb17c93df2350",
        "../54f1ce6f9b179e4d276c025ba91ccb17c93df2",
        "54f1ce6f9b179e4d276c025ba91ccb17c93df235\n",
        "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz",
    ):
        bad_spec = replace(baseline, hf_revision=bad_revision)
        assert revision_gate(bad_spec) is False
        with pytest.raises(FmEvalError):
            validate_spec(bad_spec)

    for bad_name in (
        "a",
        "A" * 49,
        "Bad_Name",
        "../evil",
        "bad-name",
        "bad;drop",
        "bad name",
    ):
        with pytest.raises(FmEvalError):
            validate_spec(replace(baseline, name=bad_name))

    for bad_budget in (
        replace(baseline, context_length=0),
        replace(baseline, batch_size=0),
        replace(baseline, max_minutes=0),
    ):
        with pytest.raises(FmEvalError):
            validate_spec(bad_budget)

    with pytest.raises(FmEvalError):
        select_models("1", ["nonexistent_model"])
    with pytest.raises(FmEvalError):
        select_models("invalid_tier", None)


def test_verify_post_cutoff_and_model_level_precutoff_diagnostic_behavior(
    tmp_path: Path,
) -> None:
    chronos = MODEL_REGISTRY["chronos3_tiny_zs"]
    assert chronos.cutoff_date is not None
    boundary = chronos.cutoff_date + CONTAMINATION_MARGIN
    assert verify_post_cutoff(chronos, chronos.cutoff_date) is False
    assert verify_post_cutoff(chronos, boundary) is False
    assert verify_post_cutoff(chronos, boundary + timedelta(days=1)) is True

    toto = MODEL_REGISTRY["toto2_22m_zs"]
    assert toto.cutoff_date is None
    assert verify_post_cutoff(toto, date(2020, 1, 1)) is True

    pre_dataset = build_synthetic_dataset(
        "AAA", days_count=750, end_day=date(2025, 12, 1), seed=21
    )
    post_dataset = build_synthetic_dataset(
        "BBB", days_count=750, end_day=date(2026, 12, 19), seed=22
    )
    datasets = {"AAA": pre_dataset, "BBB": post_dataset}

    loader_calls: list[str] = []

    def fail_loader(
        spec: ModelSpec, threads: int, offline: bool, device: str
    ) -> object:
        loader_calls.append(spec.name)
        raise AssertionError(
            "adapter loader must not be called when model is blocked by cutoff"
        )

    classical_dir = tmp_path / "run_blocked" / "paths" / "classical"
    classical_dir.mkdir(parents=True)
    for asset in datasets:
        save_arrays(asset_file(classical_dir, asset), {"stub": np.array([1])})

    status_blocked = run_walk_forward(
        datasets,
        tmp_path / "run_blocked",
        RunOptions(
            models=[chronos],
            resume=True,
            allow_precutoff_diagnostic=False,
            adapter_loader=fail_loader,
        ),
    )
    assert loader_calls == []
    assert status_blocked[chronos.name]["AAA"]["status"] == "skipped"
    assert status_blocked[chronos.name]["BBB"]["status"] == "skipped"

    class FakeLogRvAdapter:
        def __init__(self, spec: ModelSpec) -> None:
            self.spec = spec

        def predict_log_rv(self, inputs: list[object]) -> object:
            medians = np.full((len(inputs), 7), -8.0, dtype=float)
            return types.SimpleNamespace(medians=medians, levels=None, quantiles=None)

        def close(self) -> None:
            return None

    classical_dir_diag = tmp_path / "run_diag" / "paths" / "classical"
    classical_dir_diag.mkdir(parents=True)
    for asset in datasets:
        save_arrays(asset_file(classical_dir_diag, asset), {"stub": np.array([1])})

    status_diag = run_walk_forward(
        datasets,
        tmp_path / "run_diag",
        RunOptions(
            models=[chronos],
            resume=True,
            allow_precutoff_diagnostic=True,
            adapter_loader=lambda spec, threads, offline, device: FakeLogRvAdapter(
                spec
            ),
        ),
    )
    assert status_diag[chronos.name]["AAA"]["status"] == "completed"
    assert status_diag[chronos.name]["AAA"]["precutoff_diagnostic"] is True
    assert status_diag[chronos.name]["BBB"]["precutoff_diagnostic"] is False


def test_safe_asset_and_asset_file_reject_traversal_stablecoins_and_non_canonical(
    tmp_path: Path,
) -> None:
    rejected = [
        "",
        "   ",
        "../BTC",
        "..\\BTC",
        "BTC/ETH",
        "BTC\\ETH",
        "btc",
        " BTC ",
        "USDT",
        "USDC",
        "FDUSD",
        "DAI",
        "TUSD",
        "BUSD",
        "BTC\x00",
        "BTC;DROP",
        "BTC-USD",
        "BTC_PERP",
        "ВТС",
        "A" * 21,
    ]
    for bad_symbol in rejected:
        with pytest.raises(FmEvalError):
            safe_asset(bad_symbol)
        with pytest.raises(FmEvalError):
            asset_file(tmp_path, bad_symbol)

    assert safe_asset("BTC") == "BTC"
    resolved = asset_file(tmp_path, "BTC")
    assert resolved.parent == tmp_path
    assert resolved.name == "BTC.npz"


def test_safe_asset_and_asset_file_reject_windows_reserved_device_names_and_keep_valid_tickers(
    tmp_path: Path,
) -> None:
    reserved_names = (
        ("CON", "PRN", "AUX", "NUL")
        + tuple(f"COM{digit}" for digit in range(1, 10))
        + tuple(f"LPT{digit}" for digit in range(1, 10))
    )
    assert len(reserved_names) == 22

    for device_name in reserved_names:
        mixed_case = device_name[0] + device_name[1:].lower()
        variants = (
            device_name,
            device_name.lower(),
            mixed_case,
            f"{device_name}.txt",
            f"{device_name}.npz",
            f"{device_name}.tar.gz",
            f"{device_name}.",
            f"{device_name.lower()}.json",
            f" {device_name} ",
            f" {device_name.lower()}.npz ",
        )
        for variant in variants:
            with pytest.raises(FmEvalError):
                safe_asset(variant)
            with pytest.raises(FmEvalError):
                asset_file(tmp_path, variant)

    for extra_bad in (
        "COM\u00b9",
        "COM\u00b2",
        "COM\u00b3",
        "LPT\u00b9",
        "LPT\u00b2",
        "LPT\u00b3",
        None,
        123,
    ):
        with pytest.raises(FmEvalError):
            safe_asset(extra_bad)
        with pytest.raises(FmEvalError):
            asset_file(tmp_path, extra_bad)

    valid_similar_tickers = (
        "COMP",
        "NULS",
        "LPT",
        "COM10",
        "LPT10",
        "CONX",
        "PRNT",
        "AUXO",
        "COM0",
        "LPT0",
    )
    for ticker in valid_similar_tickers:
        assert safe_asset(ticker) == ticker
        resolved = asset_file(tmp_path, ticker)
        assert resolved == tmp_path / f"{ticker}.npz"


def test_load_snapshot_rejects_returns_hash_mismatch_pickle_and_traversal(
    tmp_path: Path,
) -> None:
    dataset = build_synthetic_dataset("AAA", days_count=400, seed=55)
    snapshot_dir = tmp_path / "snap"
    save_snapshot(
        snapshot_dir,
        [dataset],
        date(2026, 12, 19),
        [ChampionRecord("AAA", 1, "ewma", "2026-12-19T00:00:00+00:00")],
        {},
    )
    _, loaded = load_snapshot(snapshot_dir)
    assert "AAA" in loaded

    returns_tamper_dir = tmp_path / "snap_returns_tamper"
    save_snapshot(returns_tamper_dir, [dataset], date(2026, 12, 19), [], {})
    arrays = load_arrays(asset_file(returns_tamper_dir, "AAA"))
    arrays["returns"] = arrays["returns"] + 0.5
    save_arrays(asset_file(returns_tamper_dir, "AAA"), arrays)
    with pytest.raises(FmEvalError, match="snapshot hash"):
        load_snapshot(returns_tamper_dir)

    meta_traversal_dir = tmp_path / "snap_meta_traversal"
    save_snapshot(meta_traversal_dir, [dataset], date(2026, 12, 19), [], {})
    meta = json.loads((meta_traversal_dir / "meta.json").read_text(encoding="utf-8"))
    meta["assets"][0]["asset"] = "../AAA"
    (meta_traversal_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(FmEvalError):
        load_snapshot(meta_traversal_dir)

    pickle_path = tmp_path / "pickled.npz"
    np.savez(pickle_path, payload=np.array([{"evil": 1}], dtype=object))
    with pytest.raises(ValueError):
        load_arrays(pickle_path)


def test_load_snapshot_rejects_ohlcva_tampering_and_boolean_version(
    tmp_path: Path,
) -> None:
    dataset = build_synthetic_dataset("AAA", days_count=400, seed=55)

    bool_version_dir = tmp_path / "snap_bool_version"
    save_snapshot(bool_version_dir, [dataset], date(2026, 12, 19), [], {})
    bool_meta = json.loads((bool_version_dir / "meta.json").read_text(encoding="utf-8"))
    bool_meta["snapshot_version"] = True
    (bool_version_dir / "meta.json").write_text(json.dumps(bool_meta), encoding="utf-8")
    with pytest.raises(FmEvalError):
        load_snapshot(bool_version_dir)

    ohlcva_tamper_dir = tmp_path / "snap_ohlcva_tamper"
    save_snapshot(ohlcva_tamper_dir, [dataset], date(2026, 12, 19), [], {})
    ohlcva_arrays = load_arrays(asset_file(ohlcva_tamper_dir, "AAA"))
    ohlcva_arrays["ohlcva"] = np.full_like(ohlcva_arrays["ohlcva"], -999.0)
    save_arrays(asset_file(ohlcva_tamper_dir, "AAA"), ohlcva_arrays)
    with pytest.raises(FmEvalError):
        load_snapshot(ohlcva_tamper_dir)

    stealth_ohlcva_dir = tmp_path / "snap_ohlcva_stealth"
    save_snapshot(stealth_ohlcva_dir, [dataset], date(2026, 12, 19), [], {})
    stealth_arrays = load_arrays(asset_file(stealth_ohlcva_dir, "AAA"))
    stealth_arrays["ohlcva"] = stealth_arrays["ohlcva"] * 2.0
    save_arrays(asset_file(stealth_ohlcva_dir, "AAA"), stealth_arrays)
    with pytest.raises(FmEvalError, match="OHLCVA hash"):
        load_snapshot(stealth_ohlcva_dir)

    legacy_dir = tmp_path / "snap_legacy_no_ohlcva_hash"
    save_snapshot(legacy_dir, [dataset], date(2026, 12, 19), [], {})
    legacy_meta = json.loads((legacy_dir / "meta.json").read_text(encoding="utf-8"))
    legacy_meta["assets"][0].pop("ohlcva_sha256", None)
    (legacy_dir / "meta.json").write_text(json.dumps(legacy_meta), encoding="utf-8")
    _, legacy_loaded = load_snapshot(legacy_dir)
    assert "AAA" in legacy_loaded

    legacy_arrays = load_arrays(asset_file(legacy_dir, "AAA"))
    legacy_arrays["ohlcva"][0, 1] = legacy_arrays["ohlcva"][0, 2] * 0.5
    save_arrays(asset_file(legacy_dir, "AAA"), legacy_arrays)
    with pytest.raises(FmEvalError, match="invariants"):
        load_snapshot(legacy_dir)


def test_verify_kronos_repository_rejects_missing_wrong_head_and_dirty_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = MODEL_REGISTRY["kronos_small_zs"]
    assert spec.code_revision == KRONOS_CODE_REVISION

    with pytest.raises(FmEvalError, match="not set"):
        verify_kronos_repository(spec, environment={})

    missing_model_dir = tmp_path / "missing_model"
    missing_model_dir.mkdir()
    with pytest.raises(FmEvalError, match="missing model/kronos.py"):
        verify_kronos_repository(
            spec, environment={KRONOS_REPO_ENVIRONMENT: str(missing_model_dir)}
        )

    repo_dir = tmp_path / "kronos_repo"
    (repo_dir / "model").mkdir(parents=True)
    (repo_dir / "model" / "kronos.py").write_text(
        "placeholder = True\n", encoding="utf-8"
    )

    def make_runner(head_sha: str, status_output: str):
        def fake_run(
            command: list[str], **_kwargs: object
        ) -> subprocess.CompletedProcess[str]:
            if "rev-parse" in command:
                return subprocess.CompletedProcess(
                    command, 0, stdout=head_sha + "\n", stderr=""
                )
            return subprocess.CompletedProcess(
                command, 0, stdout=status_output, stderr=""
            )

        return fake_run

    monkeypatch.setattr(subprocess, "run", make_runner("0" * 40, ""))
    with pytest.raises(FmEvalError, match="HEAD does not match"):
        verify_kronos_repository(
            spec, environment={KRONOS_REPO_ENVIRONMENT: str(repo_dir)}
        )

    monkeypatch.setattr(
        subprocess, "run", make_runner(KRONOS_CODE_REVISION, " M model/kronos.py\n")
    )
    with pytest.raises(FmEvalError, match="local changes"):
        verify_kronos_repository(
            spec, environment={KRONOS_REPO_ENVIRONMENT: str(repo_dir)}
        )

    monkeypatch.setattr(
        subprocess, "run", make_runner(KRONOS_CODE_REVISION, "?? model/injected.py\n")
    )
    with pytest.raises(FmEvalError, match="local changes"):
        verify_kronos_repository(
            spec, environment={KRONOS_REPO_ENVIRONMENT: str(repo_dir)}
        )

    monkeypatch.setattr(subprocess, "run", make_runner(KRONOS_CODE_REVISION, ""))
    verified = verify_kronos_repository(
        spec, environment={KRONOS_REPO_ENVIRONMENT: str(repo_dir)}
    )
    assert verified == repo_dir.resolve()


def test_load_adapter_rejects_cuda_and_unknown_devices_for_non_kronos_models() -> None:
    for spec in MODEL_REGISTRY.values():
        if spec.adapter is AdapterKind.KRONOS:
            continue
        with pytest.raises(FmEvalError, match="CPU only"):
            load_adapter(spec, threads=2, offline=True, device="cuda")

    with pytest.raises(FmEvalError):
        load_adapter(
            MODEL_REGISTRY["chronos3_tiny_zs"], threads=2, offline=True, device="mps"
        )


def test_cli_run_rejects_cuda_upfront_for_composite_non_kronos_model(
    tmp_path: Path,
) -> None:
    dataset = build_synthetic_dataset(
        "AAA", days_count=750, end_day=date(2026, 12, 19), seed=33
    )
    snapshot_dir = tmp_path / "snap_cuda"
    save_snapshot(snapshot_dir, [dataset], date(2026, 12, 19), [], {})
    run_dir = tmp_path / "run_cuda"
    origins_h1 = np.arange(750 - 365, 750, dtype=np.int64)
    origins_h7 = np.arange(750 - 371, 750 - 6, dtype=np.int64)
    classical_dir = run_dir / "paths" / "classical"
    foundation_dir = run_dir / "paths" / "ttm_r2_zs"
    classical_dir.mkdir(parents=True)
    foundation_dir.mkdir(parents=True)
    save_arrays(
        asset_file(classical_dir, "AAA"),
        {
            "har_rv_h1_origins": origins_h1,
            "har_rv_h1_forecasts": np.full(365, 0.001),
            "har_rv_h7_origins": origins_h7,
            "har_rv_h7_forecasts": np.full(365, 0.007),
        },
    )
    save_arrays(
        asset_file(foundation_dir, "AAA"),
        {
            "h1_origins": origins_h1,
            "h1_forecasts": np.full(365, 0.001),
            "h7_origins": origins_h7,
            "h7_forecasts": np.full(365, 0.007),
        },
    )
    exit_code = fm_eval_cli.main(
        [
            "run",
            "--snapshot",
            str(snapshot_dir),
            "--out",
            str(run_dir),
            "--models",
            "ens_har_ttm_r2",
            "--device",
            "cuda",
            "--resume",
        ]
    )
    assert exit_code == fm_eval_cli.EXIT_CONFIGURATION

    with pytest.raises(FmEvalError, match="Kronos"):
        run_walk_forward(
            {"AAA": dataset},
            tmp_path / "run_mixed_cuda",
            RunOptions(
                models=[
                    MODEL_REGISTRY["kronos_small_zs"],
                    MODEL_REGISTRY["chronos3_tiny_zs"],
                ],
                device="cuda",
            ),
        )
    assert not (tmp_path / "run_mixed_cuda" / "paths").exists()


def test_read_only_market_store_enforces_query_allowlist_redacts_errors_and_never_writes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_connect: dict[str, object] = {}

    class FakeReadOnlyConnection:
        def __init__(self) -> None:
            self.read_only = False
            self.rollbacks = 0
            self.closed = False

        def cursor(self) -> object:
            raise AssertionError("cursor must not be opened for disallowed queries")

        def commit(self) -> None:
            raise AssertionError("commit must never be called on ReadOnlyMarketStore")

        def rollback(self) -> None:
            self.rollbacks += 1

        def close(self) -> None:
            self.closed = True

    fake_connection = FakeReadOnlyConnection()

    def fake_connect(conninfo: str, **kwargs: object) -> FakeReadOnlyConnection:
        captured_connect["conninfo"] = conninfo
        captured_connect.update(kwargs)
        return fake_connection

    monkeypatch.setattr(psycopg, "connect", fake_connect)
    store = ReadOnlyMarketStore.connect(
        "postgresql://ledger_ml:dummy@127.0.0.1:5433/ledger"
    )
    assert captured_connect["autocommit"] is False
    assert captured_connect["options"] == READ_ONLY_OPTIONS
    assert fake_connection.read_only is True

    forbidden_queries = [
        "INSERT INTO forecast_assets (asset) VALUES ('BTC')",
        "UPDATE model_runs SET champion = false",
        "DELETE FROM forecasts",
        "DROP TABLE model_runs",
        "SELECT * FROM events",
        "SELECT * FROM proposals",
        "SELECT * FROM settings",
        "SELECT * FROM anchors",
        "SET default_transaction_read_only = off",
        "SELECT asset FROM forecast_assets; DELETE FROM forecasts",
    ]
    for query in forbidden_queries:
        with pytest.raises(FmEvalError, match="not allowed"):
            store._fetch(query)
    assert len(ALLOWED_QUERIES) == 3
    store.close()
    assert fake_connection.closed is True

    def failing_connect(conninfo: str, **_kwargs: object) -> object:
        raise psycopg.OperationalError(f"failed connecting to {conninfo}")

    monkeypatch.setattr(psycopg, "connect", failing_connect)
    with pytest.raises(FmEvalError) as raised:
        ReadOnlyMarketStore.connect(CANARY_DB_URL)
    message = str(raised.value)
    assert CANARY_DB_SECRET not in message
    assert "postgresql://" not in message


def test_fm_eval_source_contains_no_sql_writes_no_private_tables_and_no_trust_remote_code() -> (
    None
):
    forbidden_sql = re.compile(
        r"\b(INSERT\s+INTO|UPDATE\s+\w+\s+SET|DELETE\s+FROM|DROP\s+TABLE|TRUNCATE\s+TABLE|ALTER\s+TABLE)\b",
        re.IGNORECASE,
    )
    forbidden_tables = re.compile(
        r"\b(FROM|JOIN|INTO|UPDATE|TABLE)\s+(public\.)?"
        r"(events|proposals|settings|anchors|exchange_fills|cost_basis|transaction_anomaly_confirmations)\b",
        re.IGNORECASE,
    )
    for source_path in sorted(FM_EVAL_ROOT.rglob("*.py")):
        content = source_path.read_text(encoding="utf-8")
        assert forbidden_sql.search(content) is None, (
            f"SQL write found in {source_path}"
        )
        assert forbidden_tables.search(content) is None, (
            f"private table found in {source_path}"
        )
        assert "trust_remote_code" not in content, (
            f"trust_remote_code found in {source_path}"
        )

    adapters_source = (FM_EVAL_ROOT / "adapters.py").read_text(encoding="utf-8")
    assert "cross_learning=False" in adapters_source


def test_adapters_pass_pinned_revision_offline_flag_and_never_trust_remote_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_calls: list[tuple[str, tuple[object, ...], dict[str, object]]] = []

    class FakeTorchModule(types.ModuleType):
        def set_num_threads(self, threads: int) -> None:
            return None

    class FakeTtmModel:
        config = types.SimpleNamespace(context_length=512, prediction_length=7)

        def eval(self) -> None:
            return None

    class FakeTtmClass:
        @classmethod
        def from_pretrained(cls, *args: object, **kwargs: object) -> FakeTtmModel:
            recorded_calls.append(("ttm", args, dict(kwargs)))
            return FakeTtmModel()

    class FakeChronosPipeline:
        quantiles: ClassVar[tuple[float, ...]] = (0.1, 0.5, 0.9)

    class FakeChronosClass:
        @classmethod
        def from_pretrained(
            cls, *args: object, **kwargs: object
        ) -> FakeChronosPipeline:
            recorded_calls.append(("chronos", args, dict(kwargs)))
            return FakeChronosPipeline()

    class FakeTotoModel:
        config = types.SimpleNamespace(patch_size=64)

        def eval(self) -> None:
            return None

    class FakeTotoClass:
        @classmethod
        def from_pretrained(cls, *args: object, **kwargs: object) -> FakeTotoModel:
            recorded_calls.append(("toto", args, dict(kwargs)))
            return FakeTotoModel()

    fake_ttm_module = types.ModuleType("tsfm_public.models.tinytimemixer")
    fake_ttm_module.TinyTimeMixerForPrediction = FakeTtmClass
    fake_chronos_module = types.ModuleType("chronos")
    fake_chronos_module.BaseChronosPipeline = FakeChronosClass
    fake_toto_module = types.ModuleType("toto2")
    fake_toto_module.Toto2Model = FakeTotoClass

    monkeypatch.setitem(sys.modules, "torch", FakeTorchModule("torch"))
    monkeypatch.setitem(sys.modules, "tsfm_public", types.ModuleType("tsfm_public"))
    monkeypatch.setitem(
        sys.modules, "tsfm_public.models", types.ModuleType("tsfm_public.models")
    )
    monkeypatch.setitem(
        sys.modules, "tsfm_public.models.tinytimemixer", fake_ttm_module
    )
    monkeypatch.setitem(sys.modules, "chronos", fake_chronos_module)
    monkeypatch.setitem(sys.modules, "toto2", fake_toto_module)

    ttm_spec = MODEL_REGISTRY["ttm_r2_zs"]
    chronos_spec = MODEL_REGISTRY["chronos3_tiny_zs"]
    toto_spec = MODEL_REGISTRY["toto2_22m_zs"]

    TtmR2Adapter(ttm_spec, threads=2, offline=True).close()
    Chronos3Adapter(chronos_spec, threads=2, offline=True).close()
    Toto2Adapter(toto_spec, threads=2, offline=True).close()

    assert len(recorded_calls) == 3
    expected_revisions = {
        "ttm": ttm_spec.hf_revision,
        "chronos": chronos_spec.hf_revision,
        "toto": toto_spec.hf_revision,
    }
    for label, _args, kwargs in recorded_calls:
        assert kwargs["revision"] == expected_revisions[label]
        assert kwargs["local_files_only"] is True
        assert "trust_remote_code" not in kwargs


def test_outputs_reject_nan_and_contain_no_secrets_private_keywords_or_absolute_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ML_DATABASE_URL", CANARY_DB_URL)
    for non_finite in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            write_json(tmp_path / "bad.json", {"metric": non_finite})

    run_dir = tmp_path / "eval_run_secret_path_probe"
    run_dir.mkdir()
    spec = MODEL_REGISTRY["chronos3_tiny_zs"]
    write_manifest(
        run_dir, "snapshot_clean", "score", {"tier": "1", "threads": 4}, [spec]
    )
    write_benchmark_report(
        run_dir,
        {
            "threads": 4,
            "kronos_samples_measured": 30,
            "series_count": 25,
            "models": {
                spec.name: {
                    "model": spec.name,
                    "status": "ok",
                    "load_seconds": 0.8,
                    "inference_25_seconds": 1.5,
                    "peak_rss_bytes": 500_000_000,
                    "delta_rss_bytes": 150_000_000,
                    "estimated_walk_forward_minutes": 4.7,
                    "g5_pass": True,
                }
            },
            "kronos_plan": {
                "samples": 30,
                "kronos_small_assets": None,
                "rule": "default",
            },
        },
    )
    scores = {
        "coin": [
            {
                "asset": "AAA",
                "horizon": 1,
                "model": spec.name,
                "kind": "foundation",
                "is_champion": False,
                "valid": 365,
                "failed": 0,
                "failed_share": 0.0,
                "disqualified": False,
                "qlike": 0.35,
                "qlike_skill": float("nan"),
                "dm_vs_champion_p_better": 0.01,
                "holm_p": 0.02,
                "in_mcs_90": True,
            }
        ],
        "var": [
            {
                "asset": "AAA",
                "level": 0.95,
                "var_model": f"fhs_aci_{spec.name}",
                "source_model": spec.name,
                "is_champion": False,
                "observations": 365,
                "violations": 18,
                "violation_rate": 0.0493,
                "kupiec_p": 0.91,
                "christoffersen_p": 0.85,
                "coverage_pass": True,
                "fz0_mean": -2.4,
                "fz0_dm_p_worse": 0.5,
            }
        ],
        "panel": {
            "assets": ["AAA"],
            "champions": {"AAA": {"1": "ewma", "7": "ewma"}},
            "models": {
                spec.name: {
                    "gates": {
                        "G1": True,
                        "G2": True,
                        "G3": False,
                        "G4": True,
                        "G5": True,
                    },
                    "horizons": {
                        "1": {
                            "coins": 1,
                            "significant_wins": [],
                            "panel_qlike_ratio": 0.9,
                            "panel_qlike_ratio_all_coins": 0.9,
                            "panel_boot_p": 0.2,
                            "in_mcs_coins": ["AAA"],
                        },
                        "7": {"panel_boot_p_worse": 0.5},
                    },
                    "verdict": "FAIL",
                }
            },
            "winners": [],
            "status": "FAIL_KEEP_CLASSICAL",
            "gate_7d2_lora": False,
            "gate_7d3_integration": False,
            "q5_contamination_diagnostic_required": False,
            "warnings": [],
        },
    }
    write_eval_reports(run_dir, scores)
    report_path = write_markdown_report(run_dir)
    assert report_path.is_file()

    def reject_nan_constant(token: str) -> object:
        raise ValueError(f"forbidden JSON constant: {token}")

    output_files = [
        run_dir / "manifest.json",
        run_dir / "benchmark_7d0.json",
        run_dir / "scores_coin.json",
        run_dir / "scores_var.json",
        run_dir / "scores_panel.json",
        run_dir / "scores_coin.csv",
        run_dir / "scores_var.csv",
        report_path,
    ]
    abs_root_str = str(tmp_path.resolve())
    for output_file in output_files:
        text = output_file.read_text(encoding="utf-8")
        assert CANARY_DB_SECRET not in text
        assert "postgresql://" not in text
        assert "ML_DATABASE_URL" not in text
        assert abs_root_str not in text
        assert "cost_basis" not in text
        assert re.search(r"\bevents\b", text) is None
        if output_file.suffix == ".json":
            json.loads(text, parse_constant=reject_nan_constant)


def test_bench_worker_failure_redacts_absolute_paths_and_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_path = str((tmp_path / "private_user_dir" / "secret_weights.bin").resolve())
    output_file = tmp_path / "worker_result.json"

    def fail_measure(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise OSError(f"cannot read {secret_path} for {CANARY_DB_URL}")

    monkeypatch.setattr(bench_worker, "measure", fail_measure)
    exit_code = bench_worker.main(
        [
            "--snapshot",
            str(tmp_path),
            "--model",
            "chronos3_tiny_zs",
            "--output",
            str(output_file),
        ]
    )
    assert exit_code == 1
    content = output_file.read_text(encoding="utf-8")
    assert secret_path not in content
    assert CANARY_DB_SECRET not in content
    assert "postgresql://" not in content

    from fm_eval import benchmark as benchmark_module

    def crash_subprocess(
        command: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            command,
            1,
            stdout="",
            stderr=f"Traceback: OSError {secret_path} {CANARY_DB_URL}\n",
        )

    monkeypatch.setattr(subprocess, "run", crash_subprocess)
    crashed_entry = benchmark_module._spawn(
        tmp_path,
        MODEL_REGISTRY["chronos3_tiny_zs"],
        threads=2,
        samples=30,
        offline=True,
    )
    serialized = json.dumps(crashed_entry)
    assert crashed_entry["status"] == "failed"
    assert secret_path not in serialized
    assert CANARY_DB_SECRET not in serialized
    assert "postgresql://" not in serialized


def test_g5_gate_accepts_zero_delta_rss_rejects_negative_and_handles_malformed_benchmark() -> (
    None
):
    spec = MODEL_REGISTRY["chronos3_tiny_zs"]

    zero_delta_benchmark = {
        "models": {
            spec.name: {
                "status": "ok",
                "inference_25_seconds": 1.5,
                "delta_rss_bytes": 0,
            }
        }
    }
    passed_zero, _ = _g5(spec, zero_delta_benchmark)
    assert passed_zero is True

    negative_seconds_benchmark = {
        "models": {
            spec.name: {
                "status": "ok",
                "inference_25_seconds": -5.0,
                "delta_rss_bytes": 100,
            }
        }
    }
    passed_neg_sec, _ = _g5(spec, negative_seconds_benchmark)
    assert passed_neg_sec is False

    negative_rss_benchmark = {
        "models": {
            spec.name: {
                "status": "ok",
                "inference_25_seconds": 1.0,
                "delta_rss_bytes": -1024,
            }
        }
    }
    passed_neg_rss, _ = _g5(spec, negative_rss_benchmark)
    assert passed_neg_rss is False

    nan_benchmark = {
        "models": {
            spec.name: {
                "status": "ok",
                "inference_25_seconds": float("nan"),
                "delta_rss_bytes": 100,
            }
        }
    }
    passed_nan, _ = _g5(spec, nan_benchmark)
    assert passed_nan is False

    malformed_benchmark = {"models": None}
    passed_malformed, _ = _g5(spec, malformed_benchmark)
    assert passed_malformed is False

    for bad_entry in (
        {"status": "ok", "inference_25_seconds": False, "delta_rss_bytes": 100},
        {"status": "ok", "inference_25_seconds": 1.0, "delta_rss_bytes": True},
        {"status": "ok", "inference_25_seconds": -math.inf, "delta_rss_bytes": 100},
        {"status": "ok", "inference_25_seconds": 1.0, "delta_rss_bytes": None},
    ):
        passed_bad, _ = _g5(spec, {"models": {spec.name: bad_entry}})
        assert passed_bad is False


def test_fm_eval_mcs_rejects_non_finite_losses() -> None:
    base = np.array(
        [
            [0.2, 0.3],
            [0.25, 0.35],
            [0.18, 0.31],
            [0.22, 0.29],
            [0.19, 0.33],
        ],
        dtype=float,
    )
    nan_matrix = base.copy()
    nan_matrix[2, 1] = float("nan")
    with pytest.raises((ValueError, FmEvalError)):
        fm_model_confidence_set(nan_matrix, ["ewma", "broken"], resamples=100)

    inf_matrix = base.copy()
    inf_matrix[1, 1] = float("inf")
    with pytest.raises((ValueError, FmEvalError)):
        fm_model_confidence_set(inf_matrix, ["ewma", "broken"], resamples=100)


def test_build_panel_rejects_model_with_completely_failed_h7_horizon() -> None:
    spec = MODEL_REGISTRY["chronos3_tiny_zs"]
    datasets = {
        "AAA": build_synthetic_dataset(
            "AAA", days_count=750, end_day=date(2026, 12, 19), seed=41
        ),
        "BBB": build_synthetic_dataset(
            "BBB", days_count=750, end_day=date(2026, 12, 19), seed=42
        ),
        "CCC": build_synthetic_dataset(
            "CCC", days_count=750, end_day=date(2026, 12, 19), seed=43
        ),
    }
    assets = sorted(datasets)
    champions = {asset: {1: "ewma", 7: "ewma"} for asset in assets}
    coin_rows: list[dict[str, object]] = []
    var_rows: list[dict[str, object]] = []
    losses_store: dict[tuple[str, int, str], dict[int, float]] = {}
    fz0_store: dict[tuple[str, float, str], dict[int, float]] = {}
    fm_paths: dict[tuple[str, int, str], ForecastSeries] = {}

    origins_h1 = np.arange(750 - 365, 750, dtype=np.int64)
    for asset in assets:
        losses_store[(asset, 1, "ewma")] = {int(origin): 0.60 for origin in origins_h1}
        losses_store[(asset, 1, spec.name)] = {
            int(origin): 0.30 for origin in origins_h1
        }
        losses_store[(asset, 7, "ewma")] = {
            int(origin): 0.50 for origin in range(750 - 371, 750 - 6)
        }
        losses_store[(asset, 7, spec.name)] = {}
        fm_paths[(asset, 1, spec.name)] = ForecastSeries(
            origins_h1, np.full(365, 0.001), 0
        )
        fm_paths[(asset, 7, spec.name)] = ForecastSeries(
            np.array([], dtype=np.int64), np.array([]), 365
        )
        coin_rows.append(
            {
                "asset": asset,
                "horizon": 1,
                "model": spec.name,
                "disqualified": False,
                "failed_share": 0.0,
                "qlike_common": 0.30,
                "qlike_champion_common": 0.60,
                "dm_vs_champion_p_better": 0.001,
                "holm_p": 0.001,
                "in_mcs_90": True,
            }
        )
        coin_rows.append(
            {
                "asset": asset,
                "horizon": 7,
                "model": spec.name,
                "disqualified": True,
                "failed_share": 1.0,
            }
        )
        for level in (0.95, 0.99):
            fz0_store[(asset, level, "fhs_aci_ewma")] = {
                int(origin): -2.4 for origin in origins_h1
            }
            fz0_store[(asset, level, f"fhs_aci_{spec.name}")] = {
                int(origin): -2.45 for origin in origins_h1
            }
            var_rows.append(
                {
                    "asset": asset,
                    "level": level,
                    "var_model": "fhs_aci_ewma",
                    "is_champion": True,
                    "coverage_pass": True,
                }
            )
            var_rows.append(
                {
                    "asset": asset,
                    "level": level,
                    "var_model": f"fhs_aci_{spec.name}",
                    "is_champion": False,
                    "coverage_pass": True,
                    "fz0_dm_p_worse": 0.9,
                }
            )

    benchmark = {
        "models": {
            spec.name: {
                "status": "ok",
                "inference_25_seconds": 1.5,
                "delta_rss_bytes": 100_000_000,
            }
        }
    }
    panel = build_panel(
        [spec],
        assets,
        datasets,
        coin_rows,
        var_rows,
        losses_store,
        fz0_store,
        champions,
        fm_paths,
        benchmark,
    )
    model_panel = panel["models"][spec.name]
    assert model_panel["gates"]["G3"] is False
    assert model_panel["verdict"] == "FAIL"


def test_transforms_handle_extreme_nan_inf_and_invalid_ohlc_inputs_safely() -> None:
    total_days = 750
    log_targets = np.full(total_days, -8.0, dtype=float)
    origins = np.arange(total_days - TEST_ORIGINS, total_days, dtype=np.int64)
    predictions = np.full((len(origins), 7), -8.0, dtype=float)
    predictions[0, 0] = float("nan")
    predictions[1, 0] = float("inf")
    predictions[2, 0] = -float("inf")
    predictions[3, 0] = 750.0
    smeared = duan_smearing_variances(log_targets, origins, predictions)
    assert smeared.failed[0, 0]
    assert smeared.failed[1, 0]
    assert smeared.failed[2, 0]
    assert smeared.failed[3, 0]
    one_day, _ = horizon_paths(origins, smeared.variances, smeared.failed, total_days)
    assert one_day.failed >= 4 or len(one_day.forecasts) <= 365

    bad_paths = np.ones((10, 7, 4), dtype=float) * 100.0
    bad_paths[:3, 0, 1] = 90.0
    bad_paths[:3, 0, 2] = 110.0
    result = kronos_path_variances(bad_paths, last_close=100.0)
    assert result.failed is True
    assert result.valid_paths == 7

    assert (
        kronos_path_variances(np.ones((10, 7, 4)) * 100.0, last_close=0.0).failed
        is True
    )
    assert (
        kronos_path_variances(
            np.ones((10, 7, 4)) * 100.0, last_close=float("nan")
        ).failed
        is True
    )

    grid = np.array([0.01, 0.05, 0.5, 0.95, 0.99])
    crossed = np.array([0.02, -0.05, 0.0, 0.08, 0.04])
    var_value, es_value = direct_var_es(grid, crossed, alpha=0.05)
    assert math.isfinite(var_value) and math.isfinite(es_value)
    assert 0.0 < var_value <= es_value


def test_dockerfile_forecast_and_uv_lock_isolate_fm_eval_extras() -> None:
    dockerfile_text = DOCKERFILE_PATH.read_text(encoding="utf-8")
    assert "--extra fm" not in dockerfile_text
    assert "fm-optional" not in dockerfile_text

    forecast_tree = ast.parse(FORECAST_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(forecast_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("fm_eval")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("fm_eval")

    lock_data = tomllib.loads(UV_LOCK_PATH.read_text(encoding="utf-8"))
    packages_by_name: dict[str, list[dict[str, object]]] = {}
    for entry in lock_data["package"]:
        packages_by_name.setdefault(str(entry["name"]), []).append(entry)
    root = packages_by_name["portofolio-ml"][0]
    worker_seeds = [dep["name"] for dep in root.get("dependencies", [])] + [
        dep["name"] for dep in root.get("optional-dependencies", {}).get("worker", [])
    ]
    visited: set[str] = set()
    queue = list(worker_seeds)
    while queue:
        package_name = queue.pop()
        if package_name in visited:
            continue
        visited.add(package_name)
        for package_entry in packages_by_name.get(package_name, []):
            for dependency in package_entry.get("dependencies", []):
                queue.append(str(dependency["name"]))

    assert "granite-tsfm" not in visited
    assert "toto-2" not in visited
    assert "chronos-forecasting" in visited
    torch_versions = {str(entry.get("version")) for entry in packages_by_name["torch"]}
    assert all(version.startswith("2.15.") for version in torch_versions)
    sklearn_versions = {
        str(entry.get("version")) for entry in packages_by_name["scikit-learn"]
    }
    assert sklearn_versions == {"1.9.1"}


def _postgres_admin_url() -> str | None:
    url = os.environ.get("FM_TEST_DATABASE_URL") or os.environ.get("DATABASE_URL")
    if url:
        return url
    if os.environ.get("CI") or os.environ.get("REQUIRE_DB") == "1":
        pytest.fail(
            "FM_TEST_DATABASE_URL or DATABASE_URL is required when REQUIRE_DB=1 or CI is set"
        )
    pytest.skip(
        "DATABASE_URL / FM_TEST_DATABASE_URL is not set; skipping Postgres read-only test"
    )
    return None


@contextmanager
def temporary_fm_database(admin_url: str) -> Iterator[str]:
    database_name = f"fm_eval_sec_{uuid.uuid4().hex}"
    with psycopg.connect(admin_url, autocommit=True) as admin:
        admin.execute(f'CREATE DATABASE "{database_name}"')
    target_url = admin_url.rsplit("/", 1)[0] + f"/{database_name}"
    try:
        with psycopg.connect(target_url, autocommit=True) as setup:
            setup.execute("CREATE TABLE forecast_assets (asset TEXT PRIMARY KEY)")
            setup.execute("INSERT INTO forecast_assets (asset) VALUES ('BTC')")
        yield target_url
    finally:
        with psycopg.connect(admin_url, autocommit=True) as admin:
            admin.execute(f'DROP DATABASE IF EXISTS "{database_name}" WITH (FORCE)')


def test_read_only_market_store_postgres_enforces_read_only_sql_transaction() -> None:
    admin_url = _postgres_admin_url()
    assert admin_url is not None
    with temporary_fm_database(admin_url) as target_url:
        store = ReadOnlyMarketStore.connect(target_url)
        try:
            assert store.forecast_assets() == ["BTC"]
            for statement in (
                "INSERT INTO forecast_assets (asset) VALUES ('ETH')",
                "UPDATE forecast_assets SET asset = 'SOL' WHERE asset = 'BTC'",
                "DELETE FROM forecast_assets WHERE asset = 'BTC'",
            ):
                with (
                    pytest.raises(psycopg.errors.ReadOnlySqlTransaction),
                    store._connection.cursor() as cursor,
                ):
                    cursor.execute(statement)
                store._connection.rollback()
        finally:
            store.close()
