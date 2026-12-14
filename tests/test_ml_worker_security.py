import re
import sys
import types
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

import numpy as np
import pytest

from ml_worker.config import (
    DEFAULT_HOST,
    DEFAULT_MAX_CHARACTERS_PER_TEXT,
    DEFAULT_MAX_TEXTS_PER_REQUEST,
    DEFAULT_MODEL_REVISION,
    DEFAULT_MAX_SEQUENCE_TOKENS,
    WorkerSettings,
)
from ml_worker.embedding import EmbeddingError, SentenceTransformerEmbedder

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_INFRA_DIR = REPO_ROOT.parent / "portofolio-be" / "infra"
SHA256_DIGEST_PATTERN = re.compile(r"@sha256:[0-9a-f]{64}\b")
COMMIT_SHA_PATTERN = re.compile(r"^[0-9a-f]{40}$")
ACTION_PIN_PATTERN = re.compile(r"^\s*-?\s*uses:\s*[^@\s]+@[0-9a-f]{40}\s*$")
SENSITIVE_LEAK_MARKERS = (
    "Traceback",
    'File "',
    "src/ml_worker",
    "src\\ml_worker",
    "/opt/private",
    "weights.bin",
    "C:\\secret",
    "ledger.db",
    "RuntimeError",
    "EmbeddingError",
)


class RecordingFakeEmbedder:
    def __init__(
        self,
        error_to_raise: Exception | None = None,
        dimension: int = 4,
    ) -> None:
        self._model_name = "test/fake-bge-m3"
        self._dimension = dimension
        self._error_to_raise = error_to_raise
        self.calls: list[list[str]] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self._error_to_raise is not None:
            raise self._error_to_raise
        return [[0.5, 0.5, 0.5, 0.5] for _item in texts]


def create_worker_client(
    embedder: RecordingFakeEmbedder | None = None,
    settings: WorkerSettings | None = None,
):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from ml_worker.app import create_app

    active_embedder = RecordingFakeEmbedder() if embedder is None else embedder
    active_settings = WorkerSettings() if settings is None else settings
    application = create_app(active_settings, lambda _config: active_embedder)
    return TestClient(application, raise_server_exceptions=False), active_embedder


def assert_no_internal_leakage(body_text: str) -> None:
    for marker in SENSITIVE_LEAK_MARKERS:
        assert marker not in body_text


def dockerignore_excludes(rules: list[str], relative_posix_path: str) -> bool:
    ignored = False
    target_path = PurePosixPath(relative_posix_path)
    prefixes = [relative_posix_path]
    for parent in target_path.parents:
        parent_text = parent.as_posix()
        if parent_text != ".":
            prefixes.append(parent_text)
    for raw_rule in rules:
        stripped = raw_rule.strip()
        if not stripped:
            continue
        is_negated = stripped.startswith("!")
        pattern = stripped[1:] if is_negated else stripped
        pattern = pattern.rstrip("/")
        matched = False
        if pattern == "*":
            matched = True
        elif "**" in pattern:
            regex_text = "^" + re.escape(pattern).replace(r"\*\*", ".*").replace(r"\*", "[^/]*") + "(/.*)?$"
            matched = re.match(regex_text, relative_posix_path) is not None
        else:
            for candidate in prefixes:
                if PurePosixPath(candidate).match(pattern) or candidate == pattern:
                    matched = True
                    break
        if matched:
            ignored = not is_negated
    return ignored


def extract_yaml_run_blocks(workflow_text: str) -> list[str]:
    lines = workflow_text.splitlines()
    blocks: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        match = re.match(r"^(\s*)(?:-\s+)?run:\s*(.*)$", line)
        if match is None:
            index += 1
            continue
        base_indent = len(match.group(1))
        remainder = match.group(2).strip()
        if remainder in ("|", "|-", "|+", ">", ">-", ">+"):
            script_lines: list[str] = []
            index += 1
            while index < len(lines):
                next_line = lines[index]
                if next_line.strip() == "":
                    script_lines.append("")
                    index += 1
                    continue
                next_indent = len(next_line) - len(next_line.lstrip(" "))
                if next_indent <= base_indent:
                    break
                script_lines.append(next_line)
                index += 1
            blocks.append("\n".join(script_lines))
        else:
            blocks.append(remainder)
            index += 1
    return blocks


def extract_compose_service_block(compose_text: str, service_name: str) -> str:
    lines = compose_text.splitlines()
    header = f"  {service_name}:"
    start_index = None
    for index, line in enumerate(lines):
        if line == header:
            start_index = index + 1
            break
    assert start_index is not None, f"service {service_name} not found in compose.yaml"
    collected: list[str] = []
    for line in lines[start_index:]:
        if line and not line.startswith("    ") and not line.startswith("  #"):
            break
        collected.append(line)
    return "\n".join(collected)


class TestEmbedEndpointInputValidationAndAbuse:
    @pytest.mark.parametrize(
        "extra_payload",
        [
            {"texts": ["valid note"], "model": "evil/model"},
            {"texts": ["valid note"], "batch_size": 9999},
            {"texts": ["valid note"], "dimension": 1},
            {"texts": ["valid note"], "trust_remote_code": True},
            {"texts": ["valid note"], "debug": True},
            {"texts": ["valid note"], "__class__": "override"},
        ],
    )
    def test_rejects_extra_fields_on_embed_request(self, extra_payload: dict[str, object]) -> None:
        client, embedder = create_worker_client()
        with client:
            response = client.post("/embed", json=extra_payload)
        assert response.status_code == 422
        assert embedder.calls == []

    @pytest.mark.parametrize(
        "bad_texts",
        [
            [123],
            [1.5],
            [True],
            [False],
            [None],
            [{}],
            [["nested"]],
            ["valid note", 42],
            ["valid note", None],
            ["valid note", {"text": "nested"}],
        ],
    )
    def test_rejects_non_string_elements_in_texts(self, bad_texts: list[object]) -> None:
        client, embedder = create_worker_client()
        with client:
            response = client.post("/embed", json={"texts": bad_texts})
        assert response.status_code == 422
        assert embedder.calls == []

    @pytest.mark.parametrize(
        ("raw_body", "content_type"),
        [
            (b'{"texts": "single string"}', "application/json"),
            (b'{"texts": 123}', "application/json"),
            (b'{"texts": null}', "application/json"),
            (b'{"texts": {}}', "application/json"),
            (b'{"texts": true}', "application/json"),
            (b"{}", "application/json"),
            (b"[]", "application/json"),
            (b"null", "application/json"),
            (b'"raw string"', "application/json"),
            (b"", "application/json"),
            (b'{"texts": ["unterminated"', "application/json"),
            (b'{"texts": ["valid note"]}', "text/plain"),
        ],
    )
    def test_rejects_wrong_top_level_and_texts_types(
        self, raw_body: bytes, content_type: str
    ) -> None:
        client, embedder = create_worker_client()
        with client:
            response = client.post(
                "/embed",
                content=raw_body,
                headers={"Content-Type": content_type},
            )
        assert response.status_code in (400, 415, 422)
        assert embedder.calls == []
        assert_no_internal_leakage(response.text)

    def test_rejects_oversized_whitespace_padded_json_with_413(self) -> None:
        client, embedder = create_worker_client()
        oversized_padded = b'{"texts": ["ok"]' + (b" " * (5 * 1024 * 1024)) + b"}"
        with client:
            response = client.post(
                "/embed",
                content=oversized_padded,
                headers={"Content-Type": "application/json"},
            )
        assert response.status_code == 413
        assert embedder.calls == []

    def test_rejects_oversized_text_json_body_with_413(self) -> None:
        client, embedder = create_worker_client()
        oversized_string = b'{"texts": ["' + (b"a" * (5 * 1024 * 1024)) + b'"]}'
        with client:
            response = client.post(
                "/embed",
                content=oversized_string,
                headers={"Content-Type": "application/json"},
            )
        assert response.status_code == 413
        assert embedder.calls == []

    def test_rejects_streamed_oversized_body_despite_missing_or_small_content_length(
        self,
    ) -> None:
        settings = WorkerSettings(max_body_bytes=64)
        client, embedder = create_worker_client(settings=settings)
        exact_payload = b'{"texts":["ok"]}'
        oversized_payload = b'{"texts":["' + (b"x" * 64) + b'"]}'

        def stream_chunks(raw_bytes: bytes):
            midpoint = len(raw_bytes) // 2
            yield raw_bytes[:midpoint]
            yield raw_bytes[midpoint:]

        with client:
            allowed_response = client.post(
                "/embed",
                content=exact_payload,
                headers={"Content-Type": "application/json"},
            )
            chunked_response = client.post(
                "/embed",
                content=stream_chunks(oversized_payload),
                headers={"Content-Type": "application/json"},
            )
            spoofed_header_response = client.post(
                "/embed",
                content=oversized_payload,
                headers={
                    "Content-Type": "application/json",
                    "Content-Length": "10",
                },
            )
        assert allowed_response.status_code == 200
        assert chunked_response.status_code == 413
        assert spoofed_header_response.status_code == 413
        assert embedder.calls == [["ok"]]

    @pytest.mark.parametrize(
        "raw_payload",
        [
            b'{"texts": ["\\u0000"]}',
            b'{"texts": ["thesis\\u0000injection"]}',
            b'{"texts": ["\\u0000leading"]}',
            b'{"texts": ["trailing\\u0000"]}',
        ],
    )
    def test_rejects_nul_bytes_in_embed_texts(self, raw_payload: bytes) -> None:
        client, embedder = create_worker_client()
        with client:
            response = client.post(
                "/embed",
                content=raw_payload,
                headers={"Content-Type": "application/json"},
            )
        assert response.status_code == 422
        assert embedder.calls == []

    @pytest.mark.parametrize(
        "raw_payload",
        [
            b'{"texts": ["\\ud800"]}',
            b'{"texts": ["\\udfff"]}',
            b'{"texts": ["prefix\\ud83dsuffix"]}',
        ],
    )
    def test_rejects_lone_utf16_surrogates_in_embed_texts(self, raw_payload: bytes) -> None:
        client, embedder = create_worker_client()
        with client:
            response = client.post(
                "/embed",
                content=raw_payload,
                headers={"Content-Type": "application/json"},
            )
        assert response.status_code == 422
        assert embedder.calls == []

    def test_handles_valid_rtl_and_multilingual_unicode_safely(self) -> None:
        client, embedder = create_worker_client()
        unicode_texts = [
            "portfolio thesis \u202eBTC",
            "تحليل المحفظة الرقمية",
            "资产配置与风险控制",
            "combining e\u0301 note",
        ]
        with client:
            response = client.post("/embed", json={"texts": unicode_texts})
        assert response.status_code == 200
        body = response.json()
        assert len(body["embeddings"]) == len(unicode_texts)
        assert embedder.calls == [unicode_texts]

    @pytest.mark.parametrize(
        "raw_payload",
        [
            b'{"texts": [NaN]}',
            b'{"texts": [Infinity]}',
            b'{"texts": [-Infinity]}',
            b'{"texts": ["ok"], "extra": NaN}',
        ],
    )
    def test_rejects_non_standard_json_floats_without_server_error(
        self, raw_payload: bytes
    ) -> None:
        client, embedder = create_worker_client()
        with client:
            response = client.post(
                "/embed",
                content=raw_payload,
                headers={"Content-Type": "application/json"},
            )
        assert response.status_code in (400, 422)
        assert embedder.calls == []
        assert_no_internal_leakage(response.text)

    @pytest.mark.parametrize(
        "raw_payload",
        [
            b'{"texts": ["ok"], "extra": "\\ud800"}',
            b'{"texts": "\\ud800"}',
            b'{"\\ud800": ["ok"]}',
        ],
    )
    def test_rejects_surrogates_in_invalid_fields_without_server_error(
        self, raw_payload: bytes
    ) -> None:
        client, embedder = create_worker_client()
        with client:
            response = client.post(
                "/embed",
                content=raw_payload,
                headers={"Content-Type": "application/json"},
            )
        assert response.status_code in (400, 422)
        assert embedder.calls == []
        assert_no_internal_leakage(response.text)

    def test_rejects_deeply_nested_json_without_server_error(self) -> None:
        client, embedder = create_worker_client()
        nested = b'{"texts": ' + (b"[" * 2000) + b'"a"' + (b"]" * 2000) + b"}"
        with client:
            response = client.post(
                "/embed",
                content=nested,
                headers={"Content-Type": "application/json"},
            )
        assert response.status_code in (400, 422)
        assert embedder.calls == []
        assert_no_internal_leakage(response.text)

    def test_rejects_invalid_utf8_bytes_cleanly(self) -> None:
        client, embedder = create_worker_client()
        with client:
            response = client.post(
                "/embed",
                content=b'{"texts": ["\xff\xfe"]}',
                headers={"Content-Type": "application/json"},
            )
        assert response.status_code in (400, 422)
        assert embedder.calls == []
        assert_no_internal_leakage(response.text)


class TestExposureAndErrorLeakage:
    @pytest.mark.parametrize(
        "disabled_path",
        [
            "/docs",
            "/redoc",
            "/openapi.json",
            "/docs/oauth2-redirect",
            "/openapi.yaml",
        ],
    )
    def test_docs_redoc_and_openapi_endpoints_are_disabled(self, disabled_path: str) -> None:
        client, _embedder = create_worker_client()
        with client:
            response = client.get(disabled_path)
        assert response.status_code == 404
        assert "swagger" not in response.text.lower()
        assert "openapi" not in response.text.lower()

    @pytest.mark.parametrize(
        ("method", "path"),
        [
            ("GET", "/embed"),
            ("PUT", "/embed"),
            ("DELETE", "/embed"),
            ("POST", "/health"),
            ("DELETE", "/health"),
        ],
    )
    def test_disallowed_http_methods_return_405(self, method: str, path: str) -> None:
        client, _embedder = create_worker_client()
        with client:
            response = client.request(method, path)
        assert response.status_code == 405

    def test_embed_handles_embedding_error_as_503_without_leaking_internals(self) -> None:
        failing_embedder = RecordingFakeEmbedder(
            error_to_raise=EmbeddingError("/opt/private/models/weights.bin failed")
        )
        client, _embedder = create_worker_client(embedder=failing_embedder)
        with client:
            response = client.post("/embed", json={"texts": ["sample text"]})
        assert response.status_code == 503
        assert response.headers.get("content-type", "").startswith("application/json")
        assert_no_internal_leakage(response.text)

    def test_unexpected_runtime_error_does_not_leak_paths_or_traceback(self) -> None:
        crashing_embedder = RecordingFakeEmbedder(
            error_to_raise=RuntimeError("C:\\secret\\vault\\ledger.db crash")
        )
        client, _embedder = create_worker_client(embedder=crashing_embedder)
        with client:
            response = client.post("/embed", json={"texts": ["sample text"]})
        assert response.status_code == 500
        assert_no_internal_leakage(response.text)

    def test_validation_errors_do_not_leak_paths_or_reflect_oversized_input(self) -> None:
        client, embedder = create_worker_client()
        giant_wrong_type = "Z" * 20_000
        with client:
            response = client.post("/embed", json={"texts": giant_wrong_type})
        assert response.status_code == 422
        assert embedder.calls == []
        assert_no_internal_leakage(response.text)
        assert ("Z" * 1000) not in response.text


class TestEmbedderSecurityContracts:
    def test_default_settings_bind_loopback_and_pin_40_hex_revision(self) -> None:
        settings = WorkerSettings()
        assert DEFAULT_HOST == "127.0.0.1"
        assert settings.host == "127.0.0.1"
        assert COMMIT_SHA_PATTERN.fullmatch(DEFAULT_MODEL_REVISION) is not None
        assert settings.max_texts_per_request == DEFAULT_MAX_TEXTS_PER_REQUEST
        assert settings.max_characters_per_text == DEFAULT_MAX_CHARACTERS_PER_TEXT

    def test_sentence_transformer_enforces_cpu_pinned_revision_and_no_remote_code(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, object] = {}

        class FakeSentenceTransformer:
            def __init__(
                self,
                model_name: str,
                *,
                revision: str,
                device: str,
                trust_remote_code: bool,
            ) -> None:
                captured["model_name"] = model_name
                captured["revision"] = revision
                captured["device"] = device
                captured["trust_remote_code"] = trust_remote_code
                self.max_seq_length = 0

            def get_embedding_dimension(self) -> int:
                return 4

            def encode(self, texts: list[str], **_kwargs: object) -> np.ndarray:
                return np.ones((len(texts), 4), dtype=np.float32)

        fake_module = types.ModuleType("sentence_transformers")
        fake_module.SentenceTransformer = FakeSentenceTransformer
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

        settings = WorkerSettings()
        embedder = SentenceTransformerEmbedder.from_settings(settings)
        assert captured == {
            "model_name": settings.model_name,
            "revision": DEFAULT_MODEL_REVISION,
            "device": "cpu",
            "trust_remote_code": False,
        }
        assert embedder._model.max_seq_length == DEFAULT_MAX_SEQUENCE_TOKENS

    @pytest.mark.parametrize(
        "bad_value",
        [float("nan"), float("inf"), float("-inf")],
    )
    def test_sentence_transformer_rejects_non_finite_output_vectors(
        self, monkeypatch: pytest.MonkeyPatch, bad_value: float
    ) -> None:
        class BadOutputSentenceTransformer:
            def __init__(self, *_args: object, **_kwargs: object) -> None:
                self.max_seq_length = 0

            def get_embedding_dimension(self) -> int:
                return 3

            def encode(self, _texts: list[str], **_kwargs: object) -> np.ndarray:
                return np.array([[bad_value, 0.5, 0.5]], dtype=np.float64)

        fake_module = types.ModuleType("sentence_transformers")
        fake_module.SentenceTransformer = BadOutputSentenceTransformer
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

        embedder = SentenceTransformerEmbedder.from_settings(WorkerSettings())
        with pytest.raises(EmbeddingError):
            embedder.embed(["sample query"])


class TestContainerAndWorkflowSecurity:
    def test_dockerfile_pins_digests_runs_as_uid_10001_and_uses_locked_no_dev(self) -> None:
        dockerfile_text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
        from_lines = [
            line.strip()
            for line in dockerfile_text.splitlines()
            if line.strip().startswith("FROM ")
        ]
        assert len(from_lines) >= 2
        for from_line in from_lines:
            assert SHA256_DIGEST_PATTERN.search(from_line) is not None

        assert "--uid 10001 worker" in dockerfile_text
        user_lines = [
            line.strip()
            for line in dockerfile_text.splitlines()
            if line.strip().startswith("USER ")
        ]
        assert user_lines == ["USER worker"]
        assert dockerfile_text.index("USER worker") < dockerfile_text.index("CMD ")
        assert "uv sync --locked --no-dev --extra worker" in dockerfile_text
        assert "HEALTHCHECK " in dockerfile_text
        assert "http://127.0.0.1:8765/health" in dockerfile_text
        assert "curl " not in dockerfile_text

    def test_dockerignore_uses_allowlist_and_excludes_sensitive_data(self) -> None:
        rules = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        non_empty = [line.strip() for line in rules if line.strip()]
        assert non_empty[0] == "*"

        excluded_samples = [
            ".env",
            ".env.local",
            ".git/config",
            ".venv/bin/python",
            "crypto_analyzer/portofolio.json",
            "data/ledger.dump",
            "secrets.json",
            "AGENTS.md",
            "CLAUDE.md",
            "tests/test_ml_worker_security.py",
            "src/ml_worker/__pycache__/app.cpython-312.pyc",
        ]
        for sample_path in excluded_samples:
            assert dockerignore_excludes(rules, sample_path), f"{sample_path} must be ignored"

        allowed_samples = [
            "pyproject.toml",
            "uv.lock",
            "README.md",
            "src/ml_worker/app.py",
        ]
        for sample_path in allowed_samples:
            assert not dockerignore_excludes(rules, sample_path), f"{sample_path} must be allowed"

    def test_image_workflow_blocks_script_injection_pins_actions_and_protects_token(
        self,
    ) -> None:
        workflow_text = (
            REPO_ROOT / ".github" / "workflows" / "image.yml"
        ).read_text(encoding="utf-8")

        assert 'tags: ["v*"]' in workflow_text
        assert "write-all" not in workflow_text
        assert "persist-credentials: false" in workflow_text

        uses_lines = [
            line for line in workflow_text.splitlines() if re.match(r"^\s*-?\s*uses:", line)
        ]
        assert uses_lines
        for uses_line in uses_lines:
            assert ACTION_PIN_PATTERN.match(uses_line) is not None

        run_blocks = extract_yaml_run_blocks(workflow_text)
        assert run_blocks
        for script_block in run_blocks:
            assert "${{" not in script_block
            assert "--password " not in script_block
            assert " -p " not in script_block
            assert not re.search(r"\becho\b.*TOKEN", script_block)
            assert "printenv" not in script_block

        combined_scripts = "\n".join(run_blocks)
        assert "--password-stdin" in combined_scripts
        assert "docker logout ghcr.io" in combined_scripts

    def test_compose_binds_ml_worker_and_db_to_loopback_only(self) -> None:
        compose_path = BACKEND_INFRA_DIR / "compose.yaml"
        if not compose_path.is_file():
            pytest.skip("portofolio-be sibling repo not present in this checkout")
        compose_text = compose_path.read_text(encoding="utf-8")

        for service_name in ("db", "ml-worker"):
            block = extract_compose_service_block(compose_text, service_name)
            port_matches = re.findall(r'^\s*-\s*"([^"]+:\d+)"\s*$', block, re.MULTILINE)
            assert port_matches, f"{service_name} must declare a port mapping"
            for port_mapping in port_matches:
                assert port_mapping.startswith("127.0.0.1:"), (
                    f"{service_name} port {port_mapping} must bind to 127.0.0.1 only"
                )

        worker_block = extract_compose_service_block(compose_text, "ml-worker")
        assert 'profiles: ["ml"]' in worker_block
        assert ":/knowledge:ro" in worker_block
        assert "RAG_LLM_BILLING_TIER: ${RAG_LLM_BILLING_TIER:-free}" in worker_block
        assert "RAG_DATABASE_CLASS: ${RAG_DATABASE_CLASS:-real}" in worker_block

    def test_postgres_dockerfile_pins_base_digest_and_deb_checksum(self) -> None:
        dockerfile_path = BACKEND_INFRA_DIR / "postgres" / "Dockerfile"
        if not dockerfile_path.is_file():
            pytest.skip("portofolio-be sibling repo not present in this checkout")
        dockerfile_text = dockerfile_path.read_text(encoding="utf-8")
        assert SHA256_DIGEST_PATTERN.search(dockerfile_text) is not None
        assert re.search(r"ADD\s+--checksum=sha256:[0-9a-f]{64}\b", dockerfile_text) is not None
        assert "https://github.com/paradedb/paradedb/releases/download/" in dockerfile_text
        assert "rm -rf /var/lib/apt/lists/* /tmp/pg_search.deb" in dockerfile_text

    def test_env_example_contains_no_real_secrets(self) -> None:
        env_example_path = BACKEND_INFRA_DIR / ".env.example"
        if not env_example_path.is_file():
            pytest.skip("portofolio-be sibling repo not present in this checkout")
        env_text = env_example_path.read_text(encoding="utf-8")
        for key in (
            "ML_TAG",
            "ML_POSTGRES_PASSWORD",
            "ML_GEMINI_API_KEY",
            "POSTGRES_RUNTIME_PASSWORD",
        ):
            assert re.search(rf"^{key}=\s*$", env_text, re.MULTILINE) is not None
        for secret_prefix in ("AIza", "ghp_", "github_pat_", "sk-"):
            assert secret_prefix not in env_text
