import re
from pathlib import Path

import pytest
import yaml

ML_REPO_ROOT = Path(__file__).resolve().parents[1]
BE_REPO_ROOT = ML_REPO_ROOT.parent / "portofolio-be"
COMPOSE_PATH = BE_REPO_ROOT / "infra" / "compose.yaml"
ML_GRANTS_PATH = BE_REPO_ROOT / "infra" / "ml-grants.sql"
MIGRATIONS_DIR = BE_REPO_ROOT / "crates" / "adapter-postgres" / "migrations"
DOCKERFILE_PATH = ML_REPO_ROOT / "Dockerfile"
MEMORY_LIMIT_PATTERN = re.compile(r"^(\d+(?:\.\d+)?)([bkmg])?$", re.IGNORECASE)
MEMORY_UNIT_MULTIPLIERS = {
    None: 1,
    "b": 1,
    "k": 1024,
    "m": 1024**2,
    "g": 1024**3,
}
MAX_FORECAST_MEMORY_BYTES = 2 * 1024**3
DEFAULT_ENV_PATTERN = re.compile(r"^\$\{[A-Z0-9_]+:-([^}]+)\}$")


def _ml_forecast_service(compose_text: str) -> dict[str, object]:
    document = yaml.safe_load(compose_text)
    assert isinstance(document, dict)
    services = document.get("services")
    assert isinstance(services, dict)
    service = services.get("ml-forecast")
    assert isinstance(service, dict)
    return service


def _parse_memory_limit_bytes(raw_limit: object) -> int:
    assert not isinstance(raw_limit, bool)
    if isinstance(raw_limit, int):
        return raw_limit
    assert isinstance(raw_limit, str)
    matched = MEMORY_LIMIT_PATTERN.fullmatch(raw_limit.strip())
    assert matched is not None, f"unrecognized mem_limit format: {raw_limit!r}"
    magnitude = float(matched.group(1))
    unit_token = matched.group(2)
    multiplier = MEMORY_UNIT_MULTIPLIERS[
        None if unit_token is None else unit_token.lower()
    ]
    return int(magnitude * multiplier)


def _default_thread_count(raw_env_value: object) -> int:
    if isinstance(raw_env_value, int) and not isinstance(raw_env_value, bool):
        return raw_env_value
    assert isinstance(raw_env_value, str)
    matched = DEFAULT_ENV_PATTERN.fullmatch(raw_env_value.strip())
    text = matched.group(1) if matched is not None else raw_env_value.strip()
    assert text.isascii() and text.isdigit()
    return int(text)


def test_compose_ml_forecast_enforces_network_secret_volume_and_chronos_isolation() -> (
    None
):
    if not COMPOSE_PATH.is_file():
        pytest.skip("sibling portofolio-be/infra/compose.yaml not present")
    compose_text = COMPOSE_PATH.read_text(encoding="utf-8")
    service = _ml_forecast_service(compose_text)

    assert service.get("profiles") == ["ml"]
    assert "ports" not in service
    assert service.get("network_mode") != "host"
    assert service.get("pid") != "host"
    assert service.get("ipc") != "host"
    assert service.get("privileged") is not True
    assert service.get("user") != "root"
    assert service.get("command") == ["/app/.venv/bin/ml-worker-forecast", "--daemon"]

    environment = service.get("environment")
    assert isinstance(environment, dict)
    assert environment.get("PGUSER") == "${ML_POSTGRES_USER:-ledger_ml}"
    assert environment.get("ML_CHRONOS_ENABLED") == "${ML_CHRONOS_ENABLED:-true}"
    assert environment.get("ML_CHRONOS_OFFLINE") == "${ML_CHRONOS_OFFLINE:-false}"
    assert environment.get("ML_CHRONOS_THREADS") == "${ML_CHRONOS_THREADS:-4}"
    assert "ML_CHRONOS_REVISION" not in environment
    assert "GEMINI_API_KEY" not in environment
    for key, value in environment.items():
        assert not str(key).startswith("RAG_")
        rendered = str(value)
        assert "${POSTGRES_USER" not in rendered
        assert "${POSTGRES_PASSWORD" not in rendered
        assert "/knowledge" not in rendered

    volumes = service.get("volumes")
    assert volumes == ["ml-models:/models"]
    for volume_entry in volumes:
        entry_text = str(volume_entry)
        assert not entry_text.startswith(("/", "./", "../", "~", "${"))
        assert "docker.sock" not in entry_text
        assert "/knowledge" not in entry_text


def test_compose_ml_forecast_enforces_resource_limits_and_linux_hardening() -> None:
    if not COMPOSE_PATH.is_file():
        pytest.skip("sibling portofolio-be/infra/compose.yaml not present")
    compose_text = COMPOSE_PATH.read_text(encoding="utf-8")
    service = _ml_forecast_service(compose_text)

    assert "mem_limit" in service
    memory_bytes = _parse_memory_limit_bytes(service["mem_limit"])
    assert 0 < memory_bytes <= MAX_FORECAST_MEMORY_BYTES

    cpus = service.get("cpus")
    assert isinstance(cpus, (int, float)) and not isinstance(cpus, bool)
    assert cpus > 0
    environment = service.get("environment")
    assert isinstance(environment, dict)
    expected_threads = _default_thread_count(environment.get("ML_CHRONOS_THREADS"))
    assert float(cpus) == float(expected_threads) == 4.0

    cap_drop = service.get("cap_drop")
    assert isinstance(cap_drop, list)
    assert "ALL" in [str(capability).upper() for capability in cap_drop]
    assert not service.get("cap_add")
    assert service.get("privileged") is not True

    security_opt = service.get("security_opt")
    assert isinstance(security_opt, list)
    normalized_options = [str(option).strip().lower() for option in security_opt]
    assert "no-new-privileges:true" in normalized_options
    for forbidden_option in (
        "seccomp:unconfined",
        "seccomp=unconfined",
        "apparmor:unconfined",
        "apparmor=unconfined",
        "label:disable",
    ):
        assert forbidden_option not in normalized_options


def test_compose_yaml_parser_distinguishes_block_style_security_opt_from_volumes() -> (
    None
):
    sample_compose = (
        "services:\n"
        "  ml-forecast:\n"
        "    image: ghcr.io/hyperionez/zenith-ml:v0.3.0\n"
        "    volumes:\n"
        "      - ml-models:/models\n"
        "    cap_drop:\n"
        "      - ALL\n"
        "    security_opt:\n"
        "      - no-new-privileges:true\n"
    )
    service = _ml_forecast_service(sample_compose)
    assert service["volumes"] == ["ml-models:/models"]
    assert service["cap_drop"] == ["ALL"]
    assert service["security_opt"] == ["no-new-privileges:true"]


def test_dockerfile_pins_digests_uses_non_root_worker_and_excludes_fm_extras() -> None:
    text = DOCKERFILE_PATH.read_text(encoding="utf-8")
    from_lines = [
        line.strip() for line in text.splitlines() if line.strip().startswith("FROM ")
    ]
    assert len(from_lines) == 2
    for from_line in from_lines:
        assert "@sha256:" in from_line
    assert "USER worker" in text
    assert "--uid 10001 worker" in text
    assert "HF_HOME=/models" in text
    assert "uv sync --locked --no-dev --extra worker" in text
    assert "--extra fm" not in text
    assert "fm-optional" not in text


def test_ml_grants_forbids_private_tables_and_destructive_forecast_privileges() -> None:
    if not ML_GRANTS_PATH.is_file():
        pytest.skip("sibling portofolio-be/infra/ml-grants.sql not present")
    text = ML_GRANTS_PATH.read_text(encoding="utf-8")
    forbidden_tables = (
        "events",
        "proposals",
        "settings",
        "anchors",
        "exchange_fills",
        "prices_1h",
        "transaction_anomaly_confirmations",
        "reconciliation_resolutions",
    )
    for table_name in forbidden_tables:
        assert re.search(rf"\b{table_name}\b", text, re.IGNORECASE) is None, (
            f"ml-grants.sql must not reference {table_name}"
        )

    for append_only_table in ("price_history_1h", "model_runs", "forecasts"):
        grant_lines = [
            line
            for line in text.splitlines()
            if re.search(rf"\b{append_only_table}\b", line)
        ]
        assert len(grant_lines) == 1
        assert "UPDATE" not in grant_lines[0].upper()
        assert "DELETE" not in grant_lines[0].upper()
        assert "TRUNCATE" not in grant_lines[0].upper()


def test_backend_migrations_remain_frozen_at_0021_for_phase_7d3() -> None:
    if not MIGRATIONS_DIR.is_dir():
        pytest.skip("sibling portofolio-be migrations directory not present")
    migration_files = sorted(path.name for path in MIGRATIONS_DIR.glob("*.sql"))
    assert len(migration_files) == 21
    assert migration_files[0].startswith("0001_")
    assert migration_files[-1] == "0021_anomaly_confirmation_note.sql"
