import math
from collections.abc import Sequence
from threading import Lock
from typing import Protocol

from ml_worker.config import QuerySettings


class RerankError(RuntimeError):
    pass


class Reranker(Protocol):
    @property
    def model_name(self) -> str: ...

    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str,
        model_revision: str,
        max_tokens: int,
        batch_size: int,
    ) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(
            model_name,
            revision=model_revision,
            device="cpu",
            trust_remote_code=False,
            max_length=max_tokens,
            activation_fn=torch.nn.Sigmoid(),
        )
        self._model_name = model_name
        self._batch_size = batch_size
        self._lock = Lock()

    @classmethod
    def from_settings(cls, settings: QuerySettings) -> "CrossEncoderReranker":
        return cls(
            model_name=settings.reranker_name,
            model_revision=settings.reranker_revision,
            max_tokens=settings.rerank_max_tokens,
            batch_size=settings.rerank_batch_size,
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        pairs = [(query, passage) for passage in passages]
        with self._lock:
            raw = self._model.predict(
                pairs,
                batch_size=self._batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        scores = [float(value) for value in raw.tolist()]
        if len(scores) != len(passages):
            raise RerankError("reranker returned an unexpected number of scores")
        if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in scores):
            raise RerankError("reranker returned a score outside 0 to 1")
        return scores
