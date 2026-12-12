from typing import Protocol

import httpx

from ml_worker.config import IndexingSettings
from ml_worker.rag.gemini import GeminiClient

PROMPT_VERSION = "contextual-retrieval-v1"
MAX_OUTPUT_TOKENS = 200
MAX_PREFIX_CHARACTERS = 1000
USER_AGENT = "zenith-ml-indexer"

SYSTEM_INSTRUCTION = (
    "You help a search index. You receive a whole document and one chunk taken from it. "
    "Write one or two short sentences that situate the chunk within the document, naming "
    "the asset, topic and time the chunk is about when the document states them, so the "
    "chunk can be found by search. Write in the language of the document. Answer with the "
    "context only, with no preamble and no quotation of the chunk."
)


class ContextGenerator(Protocol):
    @property
    def signature(self) -> str: ...

    def describe(self, document_text: str, chunk_text: str) -> str | None: ...


class NoContextGenerator:
    @property
    def signature(self) -> str:
        return "none"

    def describe(self, document_text: str, chunk_text: str) -> str | None:
        return None


class GeminiContextGenerator:
    def __init__(self, gemini: GeminiClient) -> None:
        self._gemini = gemini

    @classmethod
    def from_settings(
        cls, settings: IndexingSettings, client: httpx.Client
    ) -> "GeminiContextGenerator":
        return cls(
            GeminiClient(
                client=client,
                base_url=settings.gemini_base_url,
                api_key=settings.gemini_api_key,
                model=settings.context_model,
                requests_per_minute=settings.llm_requests_per_minute,
                max_retries=settings.llm_max_retries,
            )
        )

    @property
    def signature(self) -> str:
        return f"gemini:{self._gemini.model}:{PROMPT_VERSION}"

    def describe(self, document_text: str, chunk_text: str) -> str | None:
        text = self._gemini.generate(
            SYSTEM_INSTRUCTION,
            [
                f"<document>\n{document_text}\n</document>",
                f"<chunk>\n{chunk_text}\n</chunk>",
            ],
            MAX_OUTPUT_TOKENS,
        )
        return None if text is None else clean_prefix(text)


def clean_prefix(text: str) -> str | None:
    return clean_text(text, MAX_PREFIX_CHARACTERS)


def clean_text(text: str, limit: int) -> str | None:
    collapsed = " ".join(text.replace("\x00", " ").split())
    if not collapsed:
        return None
    if len(collapsed) <= limit:
        return collapsed
    cut = collapsed[:limit]
    boundary = cut.rfind(" ")
    return (cut[:boundary] if boundary > 0 else cut).strip() or None
