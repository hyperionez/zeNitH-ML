from collections.abc import Sequence
from threading import Lock
from typing import Protocol

import numpy

from ml_worker.config import WorkerSettings


class EmbeddingError(RuntimeError):
    pass


class Embedder(Protocol):
    @property
    def model_name(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    def __init__(
        self,
        model_name: str,
        model_revision: str,
        batch_size: int,
        max_sequence_tokens: int,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(
            model_name,
            revision=model_revision,
            device="cpu",
            trust_remote_code=False,
        )
        self._model.max_seq_length = max_sequence_tokens
        dimension = self._model.get_embedding_dimension()
        if dimension is None or int(dimension) < 1:
            raise EmbeddingError(
                f"model {model_name} does not report a positive embedding dimension"
            )
        self._model_name = model_name
        self._dimension = int(dimension)
        self._batch_size = batch_size
        self._lock = Lock()

    @classmethod
    def from_settings(cls, settings: WorkerSettings) -> "SentenceTransformerEmbedder":
        return cls(
            model_name=settings.model_name,
            model_revision=settings.model_revision,
            batch_size=settings.batch_size,
            max_sequence_tokens=settings.max_sequence_tokens,
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        with self._lock:
            vectors = self._model.encode(
                list(texts),
                batch_size=self._batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        matrix = numpy.asarray(vectors, dtype=numpy.float64)
        if matrix.shape != (len(texts), self._dimension):
            raise EmbeddingError("model returned vectors with an unexpected shape")
        if not bool(numpy.isfinite(matrix).all()):
            raise EmbeddingError("model returned vectors with non-finite values")
        rows: list[list[float]] = matrix.tolist()
        return rows
