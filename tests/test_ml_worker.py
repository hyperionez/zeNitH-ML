import math
import os
import sys
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from types import ModuleType
from typing import Any, cast

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ml_worker.app import create_app
from ml_worker.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_HOST,
    DEFAULT_MAX_BODY_BYTES,
    DEFAULT_MAX_CHARACTERS_PER_TEXT,
    DEFAULT_MAX_SEQUENCE_TOKENS,
    DEFAULT_MAX_TEXTS_PER_REQUEST,
    DEFAULT_MODEL_NAME,
    DEFAULT_MODEL_REVISION,
    DEFAULT_PORT,
    ConfigurationError,
    WorkerSettings,
)
from ml_worker.embedding import EmbeddingError, SentenceTransformerEmbedder


class FakeEmbedder:
    def __init__(self, model_name: str = "fake/bge-m3", dimension: int = 4) -> None:
        self._model_name = model_name
        self._dimension = dimension
        self.calls: list[list[str]] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        batch = list(texts)
        self.calls.append(batch)
        return [self._vector_for(text) for text in batch]

    def _vector_for(self, text: str) -> list[float]:
        raw = [
            float(len(text) + position + 1)
            + float(sum(ord(character) for character in text) % 97) * 0.01
            for position in range(self._dimension)
        ]
        norm = math.sqrt(sum(component * component for component in raw))
        return [component / norm for component in raw]


class FailingEmbedder(FakeEmbedder):
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        raise EmbeddingError("internal backend failure at /srv/models/private.bin")


class DummySearchService:
    def search(self, request: Any) -> Any:
        raise AssertionError(f"unexpected search call: {request}")


def _install_fake_sentence_transformers(
    monkeypatch: pytest.MonkeyPatch,
    *,
    dimension: int | None = 3,
    encode_result: Any = None,
    encode_callback: Any = None,
) -> dict[str, Any]:
    recorded: dict[str, Any] = {
        "init": None,
        "encode_calls": [],
        "max_seq_length": None,
    }

    class FakeSentenceTransformer:
        def __init__(
            self,
            model_name: str,
            *,
            revision: str,
            device: str,
            trust_remote_code: bool,
        ) -> None:
            recorded["init"] = {
                "model_name": model_name,
                "revision": revision,
                "device": device,
                "trust_remote_code": trust_remote_code,
            }
            self._max_seq_length = 0

        @property
        def max_seq_length(self) -> int:
            return self._max_seq_length

        @max_seq_length.setter
        def max_seq_length(self, value: int) -> None:
            self._max_seq_length = value
            recorded["max_seq_length"] = value

        def get_embedding_dimension(self) -> int | None:
            return dimension

        def encode(
            self,
            texts: list[str],
            *,
            batch_size: int,
            normalize_embeddings: bool,
            convert_to_numpy: bool,
            show_progress_bar: bool,
        ) -> Any:
            recorded["encode_calls"].append(
                {
                    "texts": texts,
                    "batch_size": batch_size,
                    "normalize_embeddings": normalize_embeddings,
                    "convert_to_numpy": convert_to_numpy,
                    "show_progress_bar": show_progress_bar,
                }
            )
            if encode_callback is not None:
                return encode_callback(texts)
            if encode_result is not None:
                return encode_result
            rows = [
                [float(index + column + 1) for column in range(dimension or 1)]
                for index in range(len(texts))
            ]
            return np.asarray(rows, dtype=np.float64)

    fake_module = ModuleType("sentence_transformers")
    cast(Any, fake_module).SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    return recorded


class TestWorkerSettings:
    def test_from_environment_uses_defaults_when_mapping_is_empty(self) -> None:
        settings = WorkerSettings.from_environment({})
        assert settings.host == DEFAULT_HOST
        assert settings.port == DEFAULT_PORT
        assert settings.model_name == DEFAULT_MODEL_NAME
        assert settings.model_revision == DEFAULT_MODEL_REVISION
        assert settings.batch_size == DEFAULT_BATCH_SIZE
        assert settings.max_sequence_tokens == DEFAULT_MAX_SEQUENCE_TOKENS
        assert settings.max_texts_per_request == DEFAULT_MAX_TEXTS_PER_REQUEST
        assert settings.max_characters_per_text == DEFAULT_MAX_CHARACTERS_PER_TEXT
        assert settings.max_body_bytes == DEFAULT_MAX_BODY_BYTES

    def test_from_environment_overrides_every_worker_variable(self) -> None:
        settings = WorkerSettings.from_environment(
            {
                "ML_WORKER_HOST": "0.0.0.0",
                "ML_WORKER_PORT": "9001",
                "ML_WORKER_MODEL_NAME": "custom/embedder",
                "ML_WORKER_MODEL_REVISION": "deadbeef1234",
                "ML_WORKER_BATCH_SIZE": "8",
                "ML_WORKER_MAX_SEQUENCE_TOKENS": "512",
                "ML_WORKER_MAX_TEXTS": "32",
                "ML_WORKER_MAX_CHARACTERS": "4096",
                "ML_WORKER_MAX_BODY_BYTES": "1048576",
            }
        )
        assert settings.host == "0.0.0.0"
        assert settings.port == 9001
        assert settings.model_name == "custom/embedder"
        assert settings.model_revision == "deadbeef1234"
        assert settings.batch_size == 8
        assert settings.max_sequence_tokens == 512
        assert settings.max_texts_per_request == 32
        assert settings.max_characters_per_text == 4096
        assert settings.max_body_bytes == 1048576

    def test_from_environment_accepts_port_and_limit_boundaries(self) -> None:
        low_settings = WorkerSettings.from_environment(
            {
                "ML_WORKER_PORT": "1",
                "ML_WORKER_BATCH_SIZE": "1",
                "ML_WORKER_MAX_SEQUENCE_TOKENS": "1",
                "ML_WORKER_MAX_TEXTS": "1",
                "ML_WORKER_MAX_CHARACTERS": "1",
                "ML_WORKER_MAX_BODY_BYTES": "1",
            }
        )
        high_port_settings = WorkerSettings.from_environment(
            {"ML_WORKER_PORT": "65535"}
        )
        assert low_settings.port == 1
        assert low_settings.batch_size == 1
        assert low_settings.max_sequence_tokens == 1
        assert low_settings.max_texts_per_request == 1
        assert low_settings.max_characters_per_text == 1
        assert low_settings.max_body_bytes == 1
        assert high_port_settings.port == 65535

    @pytest.mark.parametrize(
        ("variable", "attribute", "expected"),
        [
            ("ML_WORKER_PORT", "port", DEFAULT_PORT),
            ("ML_WORKER_BATCH_SIZE", "batch_size", DEFAULT_BATCH_SIZE),
            (
                "ML_WORKER_MAX_SEQUENCE_TOKENS",
                "max_sequence_tokens",
                DEFAULT_MAX_SEQUENCE_TOKENS,
            ),
            (
                "ML_WORKER_MAX_TEXTS",
                "max_texts_per_request",
                DEFAULT_MAX_TEXTS_PER_REQUEST,
            ),
            (
                "ML_WORKER_MAX_CHARACTERS",
                "max_characters_per_text",
                DEFAULT_MAX_CHARACTERS_PER_TEXT,
            ),
            (
                "ML_WORKER_MAX_BODY_BYTES",
                "max_body_bytes",
                DEFAULT_MAX_BODY_BYTES,
            ),
        ],
    )
    @pytest.mark.parametrize("raw_value", ["", "   ", "\t\n"])
    def test_from_environment_falls_back_to_default_for_blank_integer_variable(
        self, variable: str, attribute: str, expected: int, raw_value: str
    ) -> None:
        settings = WorkerSettings.from_environment({variable: raw_value})
        assert getattr(settings, attribute) == expected

    def test_from_environment_trims_whitespace_around_integer_values(self) -> None:
        settings = WorkerSettings.from_environment(
            {
                "ML_WORKER_PORT": "  8888  ",
                "ML_WORKER_BATCH_SIZE": "\t4\n",
            }
        )
        assert settings.port == 8888
        assert settings.batch_size == 4

    def test_from_environment_trims_whitespace_around_text_values(self) -> None:
        settings = WorkerSettings.from_environment(
            {
                "ML_WORKER_HOST": " 0.0.0.0 ",
                "ML_WORKER_MODEL_NAME": " BAAI/bge-m3 ",
                "ML_WORKER_MODEL_REVISION": " abcdef123456 ",
            }
        )
        assert settings.host == "0.0.0.0"
        assert settings.model_name == "BAAI/bge-m3"
        assert settings.model_revision == "abcdef123456"

    @pytest.mark.parametrize(
        "variable",
        [
            "ML_WORKER_PORT",
            "ML_WORKER_BATCH_SIZE",
            "ML_WORKER_MAX_SEQUENCE_TOKENS",
            "ML_WORKER_MAX_TEXTS",
            "ML_WORKER_MAX_CHARACTERS",
            "ML_WORKER_MAX_BODY_BYTES",
        ],
    )
    @pytest.mark.parametrize("raw_value", ["abc", "12.5", "1e3", "NaN"])
    def test_from_environment_rejects_non_integer_values(
        self, variable: str, raw_value: str
    ) -> None:
        with pytest.raises(ConfigurationError):
            WorkerSettings.from_environment({variable: raw_value})

    @pytest.mark.parametrize("port_value", ["0", "-1", "65536", "100000"])
    def test_from_environment_rejects_out_of_range_ports(self, port_value: str) -> None:
        with pytest.raises(ConfigurationError):
            WorkerSettings.from_environment({"ML_WORKER_PORT": port_value})

    @pytest.mark.parametrize(
        "variable",
        [
            "ML_WORKER_BATCH_SIZE",
            "ML_WORKER_MAX_SEQUENCE_TOKENS",
            "ML_WORKER_MAX_TEXTS",
            "ML_WORKER_MAX_CHARACTERS",
            "ML_WORKER_MAX_BODY_BYTES",
        ],
    )
    @pytest.mark.parametrize("limit_value", ["0", "-1", "-50"])
    def test_from_environment_rejects_non_positive_limits(
        self, variable: str, limit_value: str
    ) -> None:
        with pytest.raises(ConfigurationError):
            WorkerSettings.from_environment({variable: limit_value})

    @pytest.mark.parametrize(
        "variable",
        [
            "ML_WORKER_HOST",
            "ML_WORKER_MODEL_NAME",
            "ML_WORKER_MODEL_REVISION",
        ],
    )
    @pytest.mark.parametrize("blank_value", ["", "   ", "\t\n"])
    def test_from_environment_rejects_empty_text_settings(
        self, variable: str, blank_value: str
    ) -> None:
        with pytest.raises(ConfigurationError):
            WorkerSettings.from_environment({variable: blank_value})

    def test_from_environment_reads_process_environment_by_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ML_WORKER_HOST", "127.0.0.1")
        monkeypatch.setenv("ML_WORKER_PORT", "9123")
        monkeypatch.delenv("ML_WORKER_BATCH_SIZE", raising=False)
        settings = WorkerSettings.from_environment()
        assert settings.host == "127.0.0.1"
        assert settings.port == 9123
        assert settings.batch_size == DEFAULT_BATCH_SIZE

    def test_worker_settings_is_immutable(self) -> None:
        settings = WorkerSettings()
        with pytest.raises(FrozenInstanceError):
            cast(Any, settings).port = 9999


class TestSentenceTransformerEmbedder:
    def test_from_settings_configures_cpu_pinned_revision_without_remote_code(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorded = _install_fake_sentence_transformers(monkeypatch, dimension=1024)
        settings = WorkerSettings(
            model_name="BAAI/bge-m3",
            model_revision="5617a9f61b028005a4858fdac845db406aefb181",
            batch_size=12,
            max_sequence_tokens=768,
        )
        embedder = SentenceTransformerEmbedder.from_settings(settings)
        assert embedder.model_name == "BAAI/bge-m3"
        assert embedder.dimension == 1024
        assert recorded["init"] == {
            "model_name": "BAAI/bge-m3",
            "revision": "5617a9f61b028005a4858fdac845db406aefb181",
            "device": "cpu",
            "trust_remote_code": False,
        }
        assert recorded["max_seq_length"] == 768

    def test_init_raises_when_model_reports_no_embedding_dimension(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_fake_sentence_transformers(monkeypatch, dimension=None)
        with pytest.raises(EmbeddingError):
            SentenceTransformerEmbedder.from_settings(WorkerSettings())

    @pytest.mark.parametrize("invalid_dimension", [0, -1, -1024])
    def test_init_raises_when_model_reports_non_positive_dimension(
        self, monkeypatch: pytest.MonkeyPatch, invalid_dimension: int
    ) -> None:
        _install_fake_sentence_transformers(monkeypatch, dimension=invalid_dimension)
        with pytest.raises(EmbeddingError):
            SentenceTransformerEmbedder.from_settings(WorkerSettings())

    def test_embed_empty_sequence_returns_empty_list_without_calling_encode(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorded = _install_fake_sentence_transformers(monkeypatch, dimension=3)
        embedder = SentenceTransformerEmbedder.from_settings(WorkerSettings())
        assert embedder.embed([]) == []
        assert recorded["encode_calls"] == []

    def test_embed_passes_normalized_batch_options_and_returns_float_rows(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        expected_matrix = np.asarray(
            [[0.6, 0.8, 0.0], [0.0, 0.6, 0.8]], dtype=np.float64
        )
        recorded = _install_fake_sentence_transformers(
            monkeypatch, dimension=3, encode_result=expected_matrix
        )
        settings = WorkerSettings(batch_size=4)
        embedder = SentenceTransformerEmbedder.from_settings(settings)
        rows = embedder.embed(("first note", "second note"))
        assert rows == [[0.6, 0.8, 0.0], [0.0, 0.6, 0.8]]
        assert recorded["encode_calls"] == [
            {
                "texts": ["first note", "second note"],
                "batch_size": 4,
                "normalize_embeddings": True,
                "convert_to_numpy": True,
                "show_progress_bar": False,
            }
        ]

    def test_embed_raises_on_wrong_row_count(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_fake_sentence_transformers(
            monkeypatch,
            dimension=3,
            encode_result=np.asarray([[0.1, 0.2, 0.3]], dtype=np.float64),
        )
        embedder = SentenceTransformerEmbedder.from_settings(WorkerSettings())
        with pytest.raises(EmbeddingError):
            embedder.embed(["one", "two"])

    def test_embed_raises_on_wrong_dimension(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_fake_sentence_transformers(
            monkeypatch,
            dimension=3,
            encode_result=np.asarray([[0.1, 0.2, 0.3, 0.4]], dtype=np.float64),
        )
        embedder = SentenceTransformerEmbedder.from_settings(WorkerSettings())
        with pytest.raises(EmbeddingError):
            embedder.embed(["only one"])

    def test_embed_raises_embedding_error_on_one_dimensional_output(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_fake_sentence_transformers(
            monkeypatch,
            dimension=3,
            encode_result=np.asarray([0.5, 0.5], dtype=np.float64),
        )
        embedder = SentenceTransformerEmbedder.from_settings(WorkerSettings())
        with pytest.raises(EmbeddingError):
            embedder.embed(["first", "second"])

    def test_embed_raises_embedding_error_on_three_dimensional_output(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_fake_sentence_transformers(
            monkeypatch,
            dimension=3,
            encode_result=np.zeros((2, 3, 2), dtype=np.float64),
        )
        embedder = SentenceTransformerEmbedder.from_settings(WorkerSettings())
        with pytest.raises(EmbeddingError):
            embedder.embed(["first", "second"])

    @pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
    def test_embed_raises_embedding_error_on_non_finite_values(
        self, monkeypatch: pytest.MonkeyPatch, bad_value: float
    ) -> None:
        _install_fake_sentence_transformers(
            monkeypatch,
            dimension=3,
            encode_result=np.asarray([[bad_value, 0.0, 1.0]], dtype=np.float64),
        )
        embedder = SentenceTransformerEmbedder.from_settings(WorkerSettings())
        with pytest.raises(EmbeddingError):
            embedder.embed(["sample"])

    def test_embed_serializes_concurrent_model_encode_calls(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        active_calls = 0
        max_active_calls = 0
        counter_lock = threading.Lock()

        def tracked_encode(texts: list[str]) -> np.ndarray:
            nonlocal active_calls, max_active_calls
            with counter_lock:
                active_calls += 1
                max_active_calls = max(max_active_calls, active_calls)
            time.sleep(0.03)
            with counter_lock:
                active_calls -= 1
            return np.ones((len(texts), 3), dtype=np.float64)

        _install_fake_sentence_transformers(
            monkeypatch, dimension=3, encode_callback=tracked_encode
        )
        embedder = SentenceTransformerEmbedder.from_settings(WorkerSettings())
        barrier = threading.Barrier(2)

        def worker(label: str) -> list[list[float]]:
            barrier.wait()
            return embedder.embed([label])

        with ThreadPoolExecutor(max_workers=2) as executor:
            first_future = executor.submit(worker, "alpha")
            second_future = executor.submit(worker, "beta")
            results = [first_future.result(), second_future.result()]

        assert len(results) == 2
        assert max_active_calls == 1


class TestMlWorkerHttpApp:
    def test_health_after_lifespan_and_factory_called_once(self) -> None:
        factory_calls = 0
        embedder = FakeEmbedder(model_name="BAAI/bge-m3", dimension=1024)

        def embedder_factory(settings: WorkerSettings) -> FakeEmbedder:
            nonlocal factory_calls
            factory_calls += 1
            return embedder

        application = create_app(WorkerSettings(), embedder_factory)
        with TestClient(application) as client:
            first_health = client.get("/health")
            second_health = client.get("/health")
            embed_response = client.post("/embed", json={"texts": ["bitcoin thesis"]})

        assert first_health.status_code == 200
        assert first_health.json() == {
            "status": "ok",
            "model": "BAAI/bge-m3",
            "dimension": 1024,
            "rag_search": False,
        }
        assert second_health.status_code == 200
        assert embed_response.status_code == 200
        assert factory_calls == 1

    def test_health_reports_rag_search_enabled_when_factory_provided(self) -> None:
        embedder = FakeEmbedder(model_name="fake/bge-m3", dimension=4)
        application = create_app(
            WorkerSettings(),
            lambda settings: embedder,
            lambda loaded_embedder: DummySearchService(),
        )
        with TestClient(application) as client:
            response = client.get("/health")

        assert response.status_code == 200
        assert response.json()["rag_search"] is True

    def test_embed_returns_expected_shape_and_preserves_order(self) -> None:
        embedder = FakeEmbedder(model_name="fake/bge-m3", dimension=4)
        application = create_app(WorkerSettings(), lambda settings: embedder)
        texts = ["alpha note", "beta longer note", "gamma"]

        with TestClient(application) as client:
            forward_response = client.post("/embed", json={"texts": texts})
            reversed_response = client.post(
                "/embed", json={"texts": list(reversed(texts))}
            )

        assert forward_response.status_code == 200
        forward_body = forward_response.json()
        assert set(forward_body.keys()) == {"model", "dimension", "embeddings"}
        assert forward_body["model"] == "fake/bge-m3"
        assert forward_body["dimension"] == 4
        assert len(forward_body["embeddings"]) == len(texts)
        assert all(len(vector) == 4 for vector in forward_body["embeddings"])
        assert forward_body["embeddings"] == embedder.embed(texts)

        assert reversed_response.status_code == 200
        reversed_vectors = reversed_response.json()["embeddings"]
        assert reversed_vectors == list(reversed(forward_body["embeddings"]))
        assert forward_body["embeddings"][0] != forward_body["embeddings"][1]

    def test_embed_accepts_exact_default_limits_of_64_texts_and_8000_chars(
        self,
    ) -> None:
        embedder = FakeEmbedder(dimension=4)
        application = create_app(WorkerSettings(), lambda settings: embedder)
        exact_count_texts = [f"item-{index}" for index in range(64)]
        exact_length_text = "x" * 8000

        with TestClient(application) as client:
            count_response = client.post("/embed", json={"texts": exact_count_texts})
            length_response = client.post("/embed", json={"texts": [exact_length_text]})

        assert count_response.status_code == 200
        assert len(count_response.json()["embeddings"]) == 64
        assert length_response.status_code == 200
        assert len(length_response.json()["embeddings"]) == 1

    def test_embed_rejects_65_texts_with_422_without_calling_embedder(self) -> None:
        embedder = FakeEmbedder(dimension=4)
        application = create_app(WorkerSettings(), lambda settings: embedder)
        too_many_texts = [f"item-{index}" for index in range(65)]

        with TestClient(application) as client:
            response = client.post("/embed", json={"texts": too_many_texts})

        assert response.status_code == 422
        assert "64" in response.json()["detail"]
        assert embedder.calls == []

    def test_embed_rejects_8001_character_text_with_422_without_calling_embedder(
        self,
    ) -> None:
        embedder = FakeEmbedder(dimension=4)
        application = create_app(WorkerSettings(), lambda settings: embedder)

        with TestClient(application) as client:
            response = client.post("/embed", json={"texts": ["ok", "a" * 8001]})

        assert response.status_code == 422
        assert "texts[1]" in response.json()["detail"]
        assert "8000" in response.json()["detail"]
        assert embedder.calls == []

    def test_embed_enforces_custom_settings_limits(self) -> None:
        embedder = FakeEmbedder(dimension=4)
        settings = WorkerSettings(max_texts_per_request=2, max_characters_per_text=5)
        application = create_app(settings, lambda current_settings: embedder)

        with TestClient(application) as client:
            allowed_response = client.post("/embed", json={"texts": ["12345", "abcde"]})
            too_many_response = client.post(
                "/embed", json={"texts": ["one", "two", "three"]}
            )
            too_long_response = client.post("/embed", json={"texts": ["123456"]})

        assert allowed_response.status_code == 200
        assert too_many_response.status_code == 422
        assert too_long_response.status_code == 422
        assert len(embedder.calls) == 1

    def test_embed_enforces_exact_max_body_bytes_boundary(self) -> None:
        embedder = FakeEmbedder(dimension=4)
        exact_payload = b'{"texts":["hello"]}'
        settings = WorkerSettings(max_body_bytes=len(exact_payload))
        application = create_app(settings, lambda current_settings: embedder)

        with TestClient(application) as client:
            exact_response = client.post(
                "/embed",
                content=exact_payload,
                headers={"content-type": "application/json"},
            )
            oversized_response = client.post(
                "/embed",
                content=exact_payload + b" ",
                headers={"content-type": "application/json"},
            )

        assert exact_response.status_code == 200
        assert oversized_response.status_code == 413
        assert oversized_response.json() == {"detail": "request body is too large"}
        assert len(embedder.calls) == 1

    def test_embed_rejects_empty_texts_list_with_422(self) -> None:
        embedder = FakeEmbedder(dimension=4)
        application = create_app(WorkerSettings(), lambda settings: embedder)

        with TestClient(application) as client:
            response = client.post("/embed", json={"texts": []})

        assert response.status_code == 422
        assert embedder.calls == []

    @pytest.mark.parametrize(
        "blank_text",
        ["", " ", "   ", "\t\n\r", "\u00a0"],
    )
    def test_embed_rejects_whitespace_only_text_with_422(self, blank_text: str) -> None:
        embedder = FakeEmbedder(dimension=4)
        application = create_app(WorkerSettings(), lambda settings: embedder)

        with TestClient(application) as client:
            response = client.post("/embed", json={"texts": ["valid", blank_text]})

        assert response.status_code == 422
        assert "texts[1]" in response.json()["detail"]
        assert embedder.calls == []

    def test_embed_rejects_extra_fields_with_422(self) -> None:
        embedder = FakeEmbedder(dimension=4)
        application = create_app(WorkerSettings(), lambda settings: embedder)

        with TestClient(application) as client:
            response = client.post(
                "/embed", json={"texts": ["hello"], "unexpected": True}
            )

        assert response.status_code == 422
        assert embedder.calls == []

    def test_embed_returns_503_without_internal_detail_on_embedding_error(self) -> None:
        embedder = FailingEmbedder(dimension=4)
        application = create_app(WorkerSettings(), lambda settings: embedder)

        with TestClient(application, raise_server_exceptions=False) as client:
            response = client.post("/embed", json={"texts": ["hello"]})

        assert response.status_code == 503
        assert "/srv/models/private.bin" not in response.text
        assert "detail" in response.json()

    @pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
    def test_documentation_endpoints_are_disabled(self, path: str) -> None:
        embedder = FakeEmbedder(dimension=4)
        application = create_app(WorkerSettings(), lambda settings: embedder)

        with TestClient(application) as client:
            response = client.get(path)

        assert response.status_code == 404

    def test_rag_search_returns_503_when_search_service_is_not_configured(
        self,
    ) -> None:
        embedder = FakeEmbedder(dimension=4)
        application = create_app(WorkerSettings(), lambda settings: embedder)

        with TestClient(application) as client:
            response = client.post(
                "/rag/search",
                json={
                    "query": "bitcoin halving",
                    "as_of": "2026-12-09T00:00:00+07:00",
                },
            )

        assert response.status_code == 503


@pytest.mark.skipif(
    os.environ.get("RUN_REAL_MODEL_TESTS") != "1",
    reason="set RUN_REAL_MODEL_TESTS=1 to load real BGE-M3 weights",
)
def test_real_bge_m3_embedder_produces_normalized_1024_dim_vectors() -> None:
    embedder = SentenceTransformerEmbedder.from_settings(WorkerSettings())
    assert embedder.dimension == 1024
    vectors = embedder.embed(["bitcoin halving thesis", "ethereum staking journal"])
    assert len(vectors) == 2
    for vector in vectors:
        assert len(vector) == 1024
        norm = math.sqrt(sum(component * component for component in vector))
        assert math.isclose(norm, 1.0, rel_tol=1e-4, abs_tol=1e-4)
