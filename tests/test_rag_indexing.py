from __future__ import annotations

import json
import math
import os
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from pathlib import Path

import httpx
import psycopg
import pytest
from psycopg import sql

from ml_worker.config import (
    DEFAULT_CHUNK_CHARACTERS,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CONTEXT_MODEL,
    DEFAULT_GEMINI_BASE_URL,
    DEFAULT_KNOWLEDGE_DIR,
    DEFAULT_LLM_MAX_RETRIES,
    DEFAULT_LLM_REQUESTS_PER_MINUTE,
    DEFAULT_MAX_DOCUMENT_BYTES,
    MAX_CHUNK_CHARACTERS,
    ConfigurationError,
    IndexingSettings,
)
from ml_worker.rag import __main__ as rag_cli
from ml_worker.rag.chunking import MAX_SECTION_CHARACTERS, Chunk, MarkdownChunker
from ml_worker.rag.context_prefix import (
    MAX_PREFIX_CHARACTERS,
    PROMPT_VERSION,
    GeminiContextGenerator,
    NoContextGenerator,
    clean_prefix,
)
from ml_worker.rag.documents import (
    DOCUMENT_TYPES,
    MAX_ASSET_CHARACTERS,
    MAX_SOURCE_PATH_CHARACTERS,
    MAX_TITLE_CHARACTERS,
    DocumentError,
    discover_documents,
    load_document,
    parse_document,
)
from ml_worker.rag.gemini import (
    API_KEY_HEADER,
    MAX_RESPONSE_BYTES,
    MAX_RETRY_SECONDS,
    GeminiClient,
    GeminiError,
    GeminiErrorKind,
)
from ml_worker.rag.indexer import (
    Indexer,
    IndexingAborted,
    embedding_text,
    pipeline_signature,
)
from ml_worker.rag.privacy import (
    FREE_TIER_ON_REAL_DATABASE,
    FREE_TIER_ON_REAL_OPT_IN_WARNING,
    BillingTier,
    DatabaseClass,
    free_tier_on_real_opted_in,
    llm_privacy_block_reason,
)
from ml_worker.rag.store import (
    EMBEDDING_DIMENSION,
    ChunkRecord,
    DocumentRecord,
    IndexStoreError,
    PostgresIndexStore,
    StoredDocument,
    vector_literal,
)

BE_REPO_ROOT = Path(__file__).resolve().parents[2] / "portofolio-be"
MIGRATIONS_DIR = BE_REPO_ROOT / "crates" / "adapter-postgres" / "migrations"


def make_markdown(
    title: str = "Bitcoin Halving Thesis",
    doc_type: str = "thesis",
    written_at: str = "2026-03-01",
    asset: str | None = "BTC",
    body: str = "# Thesis\n\nHalving cuts new supply in half.",
) -> bytes:
    header_lines = [
        "---",
        f"title: {title}",
        f"doc_type: {doc_type}",
        f"written_at: {written_at}",
    ]
    if asset is not None:
        header_lines.append(f"asset: {asset}")
    header_lines.append("---")
    return ("\n".join(header_lines) + "\n\n" + body).encode("utf-8")


def unit_vector(axis: int) -> list[float]:
    values = [0.0] * EMBEDDING_DIMENSION
    values[axis] = 1.0
    return values


def utc_moment(
    year: int, month: int, day: int, hour: int = 0, minute: int = 0
) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=UTC)


def gemini_ok_payload(parts: list[dict[str, object]]) -> dict[str, object]:
    return {"candidates": [{"content": {"parts": parts}}]}


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def current(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class FakeEmbedder:
    def __init__(
        self,
        dimension: int = EMBEDDING_DIMENSION,
        model_name: str = "fake-bge-m3",
    ) -> None:
        self._dimension = dimension
        self._model_name = model_name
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
        return [
            unit_vector((index + len(text)) % self._dimension)
            for index, text in enumerate(batch)
        ]


class FakeContextGenerator:
    def __init__(
        self,
        signature: str = "fake-context:v1",
        handler: Callable[[str, str], str | None] | None = None,
    ) -> None:
        self._signature = signature
        self._handler = handler
        self.calls: list[tuple[str, str]] = []

    @property
    def signature(self) -> str:
        return self._signature

    def describe(self, document_text: str, chunk_text: str) -> str | None:
        self.calls.append((document_text, chunk_text))
        if self._handler is not None:
            return self._handler(document_text, chunk_text)
        return f"Context for {chunk_text[:24]}"


class FakeIndexStore:
    def __init__(
        self,
        lock_available: bool = True,
        initial_version: int = 0,
    ) -> None:
        self.lock_available = lock_available
        self.version = initial_version
        self.documents: dict[str, StoredDocument] = {}
        self.records: dict[str, DocumentRecord] = {}
        self.replaced: list[DocumentRecord] = []
        self.deleted: list[uuid.UUID] = []

    def try_lock(self) -> bool:
        return self.lock_available

    def stored_documents(self) -> dict[str, StoredDocument]:
        return dict(self.documents)

    def current_version(self) -> int:
        return self.version

    def replace_document(self, document: DocumentRecord) -> int:
        self.version += 1
        existing = self.documents.get(document.source_path)
        doc_id = existing.doc_id if existing is not None else uuid.uuid4()
        self.documents[document.source_path] = StoredDocument(
            doc_id=doc_id,
            source_path=document.source_path,
            content_hash=document.content_hash,
            pipeline_signature=document.pipeline_signature,
        )
        self.records[document.source_path] = document
        self.replaced.append(document)
        return self.version

    def delete_document(self, doc_id: uuid.UUID) -> int:
        self.version += 1
        self.deleted.append(doc_id)
        for source_path, stored in list(self.documents.items()):
            if stored.doc_id == doc_id:
                del self.documents[source_path]
                self.records.pop(source_path, None)
        return self.version


@pytest.mark.parametrize(
    ("database_class", "billing_tier", "expected"),
    [
        (DatabaseClass.REAL, BillingTier.FREE, FREE_TIER_ON_REAL_DATABASE),
        (DatabaseClass.DEMO, BillingTier.FREE, None),
        (DatabaseClass.DEMO, BillingTier.PAID, None),
        (DatabaseClass.REAL, BillingTier.PAID, None),
    ],
)
def test_llm_privacy_block_reason_covers_all_combinations(
    database_class: DatabaseClass,
    billing_tier: BillingTier,
    expected: str | None,
) -> None:
    assert llm_privacy_block_reason(database_class, billing_tier) == expected


def test_llm_privacy_free_tier_on_real_opt_in() -> None:
    assert (
        llm_privacy_block_reason(
            DatabaseClass.REAL, BillingTier.FREE, allow_free_tier_on_real=True
        )
        is None
    )
    assert (
        free_tier_on_real_opted_in(
            DatabaseClass.REAL, BillingTier.FREE, allow_free_tier_on_real=True
        )
        is True
    )
    assert (
        free_tier_on_real_opted_in(
            DatabaseClass.REAL, BillingTier.FREE, allow_free_tier_on_real=False
        )
        is False
    )
    assert (
        free_tier_on_real_opted_in(
            DatabaseClass.REAL, BillingTier.PAID, allow_free_tier_on_real=True
        )
        is False
    )
    assert (
        free_tier_on_real_opted_in(
            DatabaseClass.DEMO, BillingTier.FREE, allow_free_tier_on_real=True
        )
        is False
    )


def test_parse_document_accepts_valid_front_matter_and_normalizes_fields() -> None:
    raw = (
        b"---\n"
        b'title: "BTC: Halving Thesis"\n'
        b"doc_type: THESIS\n"
        b"\n"
        b"asset: 'btc'\n"
        b"written_at: 2026-03-01\n"
        b"---\n"
        b"\n"
        b"# Overview\n\nBody paragraph.\n\n"
    )

    document = parse_document("thesis/btc.md", raw)

    assert document.source_path == "thesis/btc.md"
    assert document.title == "BTC: Halving Thesis"
    assert document.doc_type == "thesis"
    assert document.asset == "BTC"
    assert document.written_at == datetime(2026, 3, 1, 16, 59, 59, 999999, tzinfo=UTC)
    assert document.body == "# Overview\n\nBody paragraph."
    assert len(document.content_hash) == 32


@pytest.mark.parametrize("doc_type", sorted(DOCUMENT_TYPES))
def test_parse_document_accepts_every_allowed_doc_type(doc_type: str) -> None:
    document = parse_document("note.md", make_markdown(doc_type=doc_type))
    assert document.doc_type == doc_type


def test_parse_document_rejects_invalid_doc_type() -> None:
    with pytest.raises(DocumentError, match="doc_type"):
        parse_document("note.md", make_markdown(doc_type="blog"))


def test_parse_document_written_at_formats() -> None:
    with_offset = parse_document(
        "offset.md", make_markdown(written_at="2026-03-01T09:30:00+07:00")
    )
    assert with_offset.written_at == utc_moment(2026, 3, 1, 2, 30)

    with_zulu = parse_document(
        "zulu.md", make_markdown(written_at="2026-03-01T02:30:00Z")
    )
    assert with_zulu.written_at == utc_moment(2026, 3, 1, 2, 30)

    with pytest.raises(DocumentError, match="offset"):
        parse_document("naive.md", make_markdown(written_at="2026-03-01T09:30:00"))

    with pytest.raises(DocumentError, match="ISO 8601"):
        parse_document("bad.md", make_markdown(written_at="01-03-2026"))


def test_parse_document_front_matter_structural_errors() -> None:
    with pytest.raises(DocumentError, match="start with"):
        parse_document("no_fm.md", b"# Missing front matter\n\nHello")

    with pytest.raises(DocumentError, match="not closed"):
        parse_document("unclosed.md", b"---\ntitle: Unclosed\ndoc_type: thesis\n")

    with pytest.raises(DocumentError, match="key: value"):
        parse_document("bad_line.md", b"---\nnot a pair\n---\n\nBody")

    with pytest.raises(DocumentError, match="not one of"):
        parse_document(
            "unknown.md",
            b"---\ntitle: Test\ndoc_type: thesis\nwritten_at: 2026-03-01\ntags: btc\n---\n\nBody",
        )

    with pytest.raises(DocumentError, match="repeated"):
        parse_document(
            "duplicate.md",
            b"---\ntitle: One\ntitle: Two\ndoc_type: thesis\nwritten_at: 2026-03-01\n---\n\nBody",
        )

    with pytest.raises(DocumentError, match="non-empty title"):
        parse_document("empty_title.md", make_markdown(title='""'))

    with pytest.raises(DocumentError, match="non-empty written_at"):
        parse_document("empty_date.md", make_markdown(written_at="   "))


def test_parse_document_title_asset_and_body_boundaries() -> None:
    exact_title = "A" * MAX_TITLE_CHARACTERS
    assert (
        parse_document("ok.md", make_markdown(title=exact_title)).title == exact_title
    )

    with pytest.raises(DocumentError, match="title"):
        parse_document("long.md", make_markdown(title="A" * (MAX_TITLE_CHARACTERS + 1)))

    without_asset = parse_document("no_asset.md", make_markdown(asset=None))
    assert without_asset.asset is None

    blank_asset = parse_document("blank_asset.md", make_markdown(asset="   "))
    assert blank_asset.asset is None

    exact_asset = "A" * MAX_ASSET_CHARACTERS
    assert (
        parse_document("ok_asset.md", make_markdown(asset=exact_asset)).asset
        == exact_asset
    )

    with pytest.raises(DocumentError, match="asset"):
        parse_document("space_asset.md", make_markdown(asset="BTC ETH"))

    with pytest.raises(DocumentError, match="asset"):
        parse_document(
            "long_asset.md", make_markdown(asset="A" * (MAX_ASSET_CHARACTERS + 1))
        )

    with pytest.raises(DocumentError, match="body is empty"):
        parse_document("empty_body.md", make_markdown(body="   \n\t\n  "))


def test_parse_document_encoding_line_endings_and_hash_normalization() -> None:
    lf_bytes = make_markdown(body="Line one\nLine two\n")
    crlf_bytes = lf_bytes.replace(b"\n", b"\r\n")
    cr_bytes = lf_bytes.replace(b"\n", b"\r")
    bom_crlf_bytes = b"\xef\xbb\xbf" + crlf_bytes

    lf_doc = parse_document("note.md", lf_bytes)
    crlf_doc = parse_document("note.md", crlf_bytes)
    cr_doc = parse_document("note.md", cr_bytes)
    bom_doc = parse_document("note.md", bom_crlf_bytes)

    assert lf_doc.content_hash == crlf_doc.content_hash
    assert lf_doc.content_hash == cr_doc.content_hash
    assert lf_doc.content_hash == bom_doc.content_hash
    assert lf_doc.body == crlf_doc.body == bom_doc.body

    with pytest.raises(DocumentError, match="NUL"):
        parse_document("nul.md", lf_bytes + b"\x00")

    with pytest.raises(DocumentError, match="UTF-8"):
        parse_document("binary.md", b"\xff\xfe\xfd")


def test_load_document_enforces_size_and_path_limits(tmp_path: Path) -> None:
    raw = make_markdown(body="Exact payload")
    note = tmp_path / "note.md"
    note.write_bytes(raw)

    loaded = load_document(tmp_path, note, max_bytes=len(raw))
    assert loaded.source_path == "note.md"

    with pytest.raises(DocumentError, match="larger than"):
        load_document(tmp_path, note, max_bytes=len(raw) - 1)

    deep = tmp_path / ("a" * 200) / ("b" * 200) / ("c" * 120 + ".md")
    deep.parent.mkdir(parents=True)
    deep.write_bytes(raw)
    assert len(deep.relative_to(tmp_path).as_posix()) > MAX_SOURCE_PATH_CHARACTERS
    with pytest.raises(DocumentError, match="too long"):
        load_document(tmp_path, deep, max_bytes=10_000)


def test_discover_documents_filters_hidden_non_md_symlinks_and_orders_stably(
    tmp_path: Path,
) -> None:
    (tmp_path / "z_last.md").write_bytes(make_markdown(title="Last"))
    (tmp_path / "a_first.MD").write_bytes(make_markdown(title="First"))
    (tmp_path / "ignored.txt").write_text("plain", encoding="utf-8")
    (tmp_path / ".hidden.md").write_bytes(make_markdown(title="Hidden file"))

    hidden_dir = tmp_path / ".git"
    hidden_dir.mkdir()
    (hidden_dir / "inside.md").write_bytes(make_markdown(title="Hidden dir"))

    nested = tmp_path / "research" / "2026"
    nested.mkdir(parents=True)
    (nested / "entry.md").write_bytes(make_markdown(title="Nested"))

    outside = tmp_path.parent / f"outside_{uuid.uuid4().hex[:8]}.md"
    outside.write_bytes(make_markdown(title="Outside"))
    symlink_path = tmp_path / "linked.md"
    symlink_created = False
    try:
        symlink_path.symlink_to(outside)
        symlink_created = True
    except OSError:
        symlink_created = False

    try:
        discovered = discover_documents(tmp_path)
    finally:
        if symlink_created and symlink_path.is_symlink():
            symlink_path.unlink()
        if outside.exists():
            outside.unlink()

    relative_paths = [
        path.relative_to(tmp_path.resolve()).as_posix() for path in discovered
    ]
    assert relative_paths == ["a_first.MD", "research/2026/entry.md", "z_last.md"]

    single_file = tmp_path / "a_first.MD"
    with pytest.raises(NotADirectoryError):
        discover_documents(single_file)

    with pytest.raises(FileNotFoundError):
        discover_documents(tmp_path / "does-not-exist")


def test_markdown_chunker_tracks_headings_sections_and_chunk_limits() -> None:
    chunker = MarkdownChunker(chunk_characters=120, chunk_overlap=20)
    assert chunker.signature == "markdown-h3+recursive:120:20"

    plain_chunks = chunker.split("Plain note without any headings.")
    assert len(plain_chunks) == 1
    assert plain_chunks[0] == Chunk(
        ord=0, section="", content="Plain note without any headings."
    )

    long_paragraph = " ".join(
        f"Sentence number {index} explains liquidity cycles." for index in range(12)
    )
    body = (
        "# Bitcoin\n\n"
        "Intro paragraph.\n\n"
        "## Supply\n\n"
        "### Halving\n\n"
        f"{long_paragraph}\n\n"
        "## Risks\n\n"
        "Regulatory risk stays relevant."
    )
    chunks = chunker.split(body)

    assert [chunk.ord for chunk in chunks] == list(range(len(chunks)))
    assert all(1 <= len(chunk.content) <= 120 for chunk in chunks)
    sections = [chunk.section for chunk in chunks]
    assert "Bitcoin" in sections
    assert "Bitcoin > Supply > Halving" in sections
    assert sections[-1] == "Bitcoin > Risks"
    assert sections.count("Bitcoin > Supply > Halving") >= 2
    assert any("# Bitcoin" in chunk.content for chunk in chunks)

    long_heading = "H" * 300
    capped_chunks = chunker.split(
        f"# {long_heading}\n\n## {long_heading}\n\nBody text."
    )
    assert all(len(chunk.section) <= MAX_SECTION_CHARACTERS for chunk in capped_chunks)


def test_indexing_settings_defaults_and_environment_parsing() -> None:
    defaults = IndexingSettings.from_environment({})
    assert defaults.knowledge_dir == Path(DEFAULT_KNOWLEDGE_DIR)
    assert defaults.database_url == ""
    assert defaults.gemini_api_key == ""
    assert defaults.gemini_base_url == DEFAULT_GEMINI_BASE_URL
    assert defaults.context_model == DEFAULT_CONTEXT_MODEL
    assert defaults.billing_tier is BillingTier.FREE
    assert defaults.database_class is DatabaseClass.REAL
    assert defaults.allow_free_tier_on_real is False
    assert defaults.chunk_characters == DEFAULT_CHUNK_CHARACTERS
    assert defaults.chunk_overlap == DEFAULT_CHUNK_OVERLAP
    assert defaults.max_document_bytes == DEFAULT_MAX_DOCUMENT_BYTES
    assert defaults.llm_requests_per_minute == DEFAULT_LLM_REQUESTS_PER_MINUTE
    assert defaults.llm_max_retries == DEFAULT_LLM_MAX_RETRIES

    custom = IndexingSettings.from_environment(
        {
            "RAG_KNOWLEDGE_DIR": "  /data/notes  ",
            "ML_DATABASE_URL": "  postgres://ledger_ml:secret-db-pass@127.0.0.1:5432/ledger  ",
            "GEMINI_API_KEY": "  AIzaSecretTestKey987654  ",
            "GEMINI_BASE_URL": "http://127.0.0.1:8088",
            "RAG_CONTEXT_MODEL": "gemini-3.5-flash",
            "RAG_LLM_BILLING_TIER": "PAID",
            "RAG_DATABASE_CLASS": "DEMO",
            "RAG_ALLOW_FREE_TIER_ON_REAL": "true",
            "RAG_CHUNK_CHARACTERS": str(MAX_CHUNK_CHARACTERS),
            "RAG_CHUNK_OVERLAP": "0",
            "RAG_MAX_DOCUMENT_BYTES": "120000",
            "RAG_LLM_REQUESTS_PER_MINUTE": "25",
            "RAG_LLM_MAX_RETRIES": "0",
        }
    )
    assert custom.knowledge_dir == Path("/data/notes")
    assert (
        custom.database_url
        == "postgres://ledger_ml:secret-db-pass@127.0.0.1:5432/ledger"
    )
    assert custom.gemini_api_key == "AIzaSecretTestKey987654"
    assert custom.gemini_base_url == "http://127.0.0.1:8088"
    assert custom.context_model == "gemini-3.5-flash"
    assert custom.billing_tier is BillingTier.PAID
    assert custom.database_class is DatabaseClass.DEMO
    assert custom.allow_free_tier_on_real is True
    assert custom.chunk_characters == MAX_CHUNK_CHARACTERS
    assert custom.chunk_overlap == 0
    assert custom.max_document_bytes == 120000
    assert custom.llm_requests_per_minute == 25
    assert custom.llm_max_retries == 0

    rendered = repr(custom)
    assert "secret-db-pass" not in rendered
    assert "AIzaSecretTestKey987654" not in rendered
    assert "database_url" not in rendered
    assert "gemini_api_key" not in rendered


@pytest.mark.parametrize(
    "base_url",
    [
        "https://generativelanguage.googleapis.com",
        "http://127.0.0.1:8080",
        "http://localhost:8080",
        "http://[::1]:8080",
    ],
)
def test_indexing_settings_accepts_https_and_loopback_http(base_url: str) -> None:
    settings = IndexingSettings.from_environment({"GEMINI_BASE_URL": base_url})
    assert settings.gemini_base_url == base_url


@pytest.mark.parametrize(
    "overrides",
    [
        {"RAG_LLM_BILLING_TIER": "enterprise"},
        {"RAG_DATABASE_CLASS": "staging"},
        {"RAG_ALLOW_FREE_TIER_ON_REAL": "1"},
        {"RAG_ALLOW_FREE_TIER_ON_REAL": "TRUE"},
        {"RAG_ALLOW_FREE_TIER_ON_REAL": "yes"},
        {"RAG_CHUNK_CHARACTERS": "0"},
        {"RAG_CHUNK_CHARACTERS": "abc"},
        {"RAG_CHUNK_CHARACTERS": str(MAX_CHUNK_CHARACTERS + 1)},
        {"RAG_CHUNK_CHARACTERS": "500", "RAG_CHUNK_OVERLAP": "500"},
        {"RAG_CHUNK_CHARACTERS": "500", "RAG_CHUNK_OVERLAP": "600"},
        {"RAG_CHUNK_OVERLAP": "-1"},
        {"RAG_MAX_DOCUMENT_BYTES": "0"},
        {"RAG_LLM_REQUESTS_PER_MINUTE": "0"},
        {"RAG_LLM_MAX_RETRIES": "-1"},
        {"RAG_CONTEXT_MODEL": "../bad"},
        {"RAG_CONTEXT_MODEL": "Gemini-Upper"},
        {"GEMINI_BASE_URL": "http://example.com"},
        {"GEMINI_BASE_URL": "http://127.0.0.2:8080"},
        {"GEMINI_BASE_URL": "ftp://generativelanguage.googleapis.com"},
        {"GEMINI_BASE_URL": "https://user:pass@generativelanguage.googleapis.com"},
        {"GEMINI_BASE_URL": "https://generativelanguage.googleapis.com?key=secret"},
        {"GEMINI_BASE_URL": "https://generativelanguage.googleapis.com#frag"},
        {"GEMINI_BASE_URL": "not-a-url"},
    ],
)
def test_indexing_settings_rejects_invalid_values(overrides: dict[str, str]) -> None:
    with pytest.raises(ConfigurationError):
        IndexingSettings.from_environment(overrides)


def test_clean_prefix_and_no_context_generator() -> None:
    no_context = NoContextGenerator()
    assert no_context.signature == "none"
    assert no_context.describe("doc", "chunk") is None

    assert clean_prefix("   \n\t\x00  ") is None
    assert clean_prefix("Hello\x00world\n  from   BTC") == "Hello world from BTC"

    long_words = " ".join(["token"] * 300)
    trimmed = clean_prefix(long_words)
    assert trimmed is not None
    assert len(trimmed) <= MAX_PREFIX_CHARACTERS
    assert not trimmed.endswith(" ")
    assert trimmed.split()[-1] == "token"

    unbroken = "x" * (MAX_PREFIX_CHARACTERS + 50)
    hard_cut = clean_prefix(unbroken)
    assert hard_cut == "x" * MAX_PREFIX_CHARACTERS


def test_gemini_context_generator_sends_document_first_and_ignores_thought_parts() -> (
    None
):
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json=gemini_ok_payload(
                [
                    {
                        "thought": True,
                        "text": "Internal reasoning that must be dropped",
                    },
                    {"text": "Bitcoin thesis note"},
                    {"text": "from March 2026."},
                ]
            ),
        )

    clock = FakeClock()
    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        gemini = GeminiClient(
            client=http_client,
            base_url="https://example.invalid",
            api_key="test-key-123",
            model="gemini-3.5-flash-lite",
            requests_per_minute=60,
            max_retries=2,
            clock=clock.current,
            sleeper=clock.sleep,
        )
        generator = GeminiContextGenerator(gemini)
        assert generator.signature == f"gemini:gemini-3.5-flash-lite:{PROMPT_VERSION}"
        prefix = generator.describe("Full document text", "Single chunk text")

    assert prefix == "Bitcoin thesis note from March 2026."
    assert len(captured) == 1
    request = captured[0]
    assert (
        str(request.url)
        == "https://example.invalid/v1beta/models/gemini-3.5-flash-lite:generateContent"
    )
    assert request.headers[API_KEY_HEADER] == "test-key-123"
    payload = json.loads(request.content.decode("utf-8"))
    parts = payload["contents"][0]["parts"]
    assert parts[0]["text"] == "<document>\nFull document text\n</document>"
    assert parts[1]["text"] == "<chunk>\nSingle chunk text\n</chunk>"
    assert payload["generationConfig"]["temperature"] == 0


def test_gemini_retries_on_429_and_503_with_body_delay_and_header_priority() -> None:
    responses = iter(
        [
            httpx.Response(
                429,
                json={"error": {"details": [{"retryDelay": "7s"}]}},
            ),
            httpx.Response(503, text="upstream busy"),
            httpx.Response(200, json=gemini_ok_payload([{"text": "Recovered prefix"}])),
        ]
    )
    clock = FakeClock()
    with httpx.Client(
        transport=httpx.MockTransport(lambda request: next(responses))
    ) as http_client:
        gemini = GeminiClient(
            client=http_client,
            base_url="https://example.invalid",
            api_key="test-key",
            model="gemini-3.5-flash-lite",
            requests_per_minute=10,
            max_retries=2,
            clock=clock.current,
            sleeper=clock.sleep,
        )
        generator = GeminiContextGenerator(gemini)
        result = generator.describe("doc", "chunk")

    assert result == "Recovered prefix"
    assert clock.sleeps == [7.0, 4.0, 2.0]

    header_responses = iter(
        [
            httpx.Response(
                429,
                headers={"Retry-After": "999"},
                json={"error": {"details": [{"retryDelay": "3s"}]}},
            ),
            httpx.Response(200, json=gemini_ok_payload([{"text": "After header cap"}])),
        ]
    )
    header_clock = FakeClock()
    with httpx.Client(
        transport=httpx.MockTransport(lambda request: next(header_responses))
    ) as http_client:
        gemini = GeminiClient(
            client=http_client,
            base_url="https://example.invalid",
            api_key="test-key",
            model="gemini-3.5-flash-lite",
            requests_per_minute=60,
            max_retries=1,
            clock=header_clock.current,
            sleeper=header_clock.sleep,
        )
        assert (
            GeminiContextGenerator(gemini).describe("doc", "chunk")
            == "After header cap"
        )
    assert header_clock.sleeps == [MAX_RETRY_SECONDS]

    non_finite_responses = iter(
        [
            httpx.Response(429, headers={"Retry-After": "nan"}),
            httpx.Response(429, headers={"Retry-After": "inf"}),
            httpx.Response(200, json=gemini_ok_payload([{"text": "Backoff ok"}])),
        ]
    )
    non_finite_clock = FakeClock()
    with httpx.Client(
        transport=httpx.MockTransport(lambda request: next(non_finite_responses))
    ) as http_client:
        gemini = GeminiClient(
            client=http_client,
            base_url="https://example.invalid",
            api_key="test-key",
            model="gemini-3.5-flash-lite",
            requests_per_minute=60,
            max_retries=2,
            clock=non_finite_clock.current,
            sleeper=non_finite_clock.sleep,
        )
        assert GeminiContextGenerator(gemini).describe("doc", "chunk") == "Backoff ok"
    assert non_finite_clock.sleeps == [2.0, 4.0]


def test_gemini_rate_limit_spacing_uses_clock_and_sleeper() -> None:
    clock = FakeClock(start=10.0)
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, json=gemini_ok_payload([{"text": "Prefix"}])
            )
        )
    ) as http_client:
        gemini = GeminiClient(
            client=http_client,
            base_url="https://example.invalid",
            api_key="test-key",
            model="gemini-3.5-flash-lite",
            requests_per_minute=10,
            max_retries=0,
            clock=clock.current,
            sleeper=clock.sleep,
        )
        generator = GeminiContextGenerator(gemini)
        generator.describe("doc", "chunk-1")
        clock.now += 1.5
        generator.describe("doc", "chunk-2")
        clock.now += 10.0
        generator.describe("doc", "chunk-3")

    assert clock.sleeps == [pytest.approx(4.5)]


def test_gemini_error_classification_block_reason_and_response_cap() -> None:
    attempts = 0

    def always_429(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(429, json={"error": {"message": "slow down"}})

    clock = FakeClock()
    with httpx.Client(transport=httpx.MockTransport(always_429)) as http_client:
        gemini = GeminiClient(
            client=http_client,
            base_url="https://example.invalid",
            api_key="test-key",
            model="gemini-3.5-flash-lite",
            requests_per_minute=60,
            max_retries=2,
            clock=clock.current,
            sleeper=clock.sleep,
        )
        with pytest.raises(GeminiError) as exhausted:
            GeminiContextGenerator(gemini).describe("doc", "chunk")
    assert attempts == 3
    assert exhausted.value.kind is GeminiErrorKind.RATE_LIMITED
    assert not exhausted.value.fatal

    for status, body, expected_kind, expected_fatal in (
        (
            429,
            '{"error":{"message":"RequestsPerDay exceeded"}}',
            GeminiErrorKind.QUOTA_EXHAUSTED,
            True,
        ),
        (401, '{"error":{"message":"unauthorized"}}', GeminiErrorKind.AUTH, True),
        (403, '{"error":{"message":"forbidden"}}', GeminiErrorKind.AUTH, True),
        (400, '{"error":{"message":"bad request"}}', GeminiErrorKind.REJECTED, False),
    ):
        call_count = 0

        def respond(
            request: httpx.Request, code: int = status, text: str = body
        ) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            return httpx.Response(code, text=text)

        with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
            gemini = GeminiClient(
                client=http_client,
                base_url="https://example.invalid",
                api_key="test-key",
                model="gemini-3.5-flash-lite",
                requests_per_minute=60,
                max_retries=2,
                clock=FakeClock().current,
                sleeper=FakeClock().sleep,
            )
            with pytest.raises(GeminiError) as raised:
                GeminiContextGenerator(gemini).describe("doc", "chunk")
        assert call_count == 1
        assert raised.value.kind is expected_kind
        assert raised.value.fatal is expected_fatal

    with httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, json={"promptFeedback": {"blockReason": "SAFETY"}}
            )
        )
    ) as http_client:
        gemini = GeminiClient(
            client=http_client,
            base_url="https://example.invalid",
            api_key="test-key",
            model="gemini-3.5-flash-lite",
            requests_per_minute=60,
            max_retries=0,
        )
        assert GeminiContextGenerator(gemini).describe("doc", "chunk") is None

    oversized_body = b"{" + (b" " * (MAX_RESPONSE_BYTES + 16)) + b"}"
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, content=oversized_body)
        )
    ) as http_client:
        gemini = GeminiClient(
            client=http_client,
            base_url="https://example.invalid",
            api_key="test-key",
            model="gemini-3.5-flash-lite",
            requests_per_minute=60,
            max_retries=0,
        )
        with pytest.raises(GeminiError) as too_large:
            GeminiContextGenerator(gemini).describe("doc", "chunk")
    assert too_large.value.kind is GeminiErrorKind.MALFORMED
    assert not too_large.value.fatal


@pytest.mark.parametrize("error_value", ["rate limited", None, []])
def test_gemini_429_with_non_object_error_field_raises_gemini_error(
    error_value: object,
) -> None:
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(429, json={"error": error_value})
        )
    ) as http_client:
        gemini = GeminiClient(
            client=http_client,
            base_url="https://example.invalid",
            api_key="test-key",
            model="gemini-3.5-flash-lite",
            requests_per_minute=60,
            max_retries=0,
        )
        with pytest.raises(GeminiError) as raised:
            GeminiContextGenerator(gemini).describe("doc", "chunk")
    assert raised.value.kind is GeminiErrorKind.RATE_LIMITED
    assert raised.value.retry_after_seconds is None


def test_pipeline_signature_and_embedding_text() -> None:
    base = pipeline_signature("chunker:1", "model-a", "rev-1", "none")
    assert len(base) == 32
    assert base != pipeline_signature("chunker:2", "model-a", "rev-1", "none")
    assert base != pipeline_signature("chunker:1", "model-b", "rev-1", "none")
    assert base != pipeline_signature("chunker:1", "model-a", "rev-2", "none")
    assert base != pipeline_signature("chunker:1", "model-a", "rev-1", "gemini:m:v1")

    chunk = Chunk(ord=0, section="Supply", content="Halving note.")
    assert embedding_text(chunk, None) == "Halving note."
    assert embedding_text(chunk, "BTC context.") == "BTC context.\n\nHalving note."


def test_indexer_lifecycle_idempotency_signature_change_removal_and_dry_run(
    tmp_path: Path,
) -> None:
    (tmp_path / "alpha.md").write_bytes(
        make_markdown(title="Alpha", asset="ALPHA", body="# Intro\n\nAlpha notes.")
    )
    (tmp_path / "beta.md").write_bytes(
        make_markdown(title="Beta", asset="BETA", body="# Intro\n\nBeta notes.")
    )

    store = FakeIndexStore()
    chunker = MarkdownChunker(chunk_characters=400, chunk_overlap=50)
    context_gen = FakeContextGenerator(signature="fake:v1")
    embedder = FakeEmbedder()
    factory_calls = 0

    def factory() -> FakeEmbedder:
        nonlocal factory_calls
        factory_calls += 1
        return embedder

    sig_v1 = pipeline_signature(
        chunker.signature, "bge-m3", "rev1", context_gen.signature
    )

    dry_report = Indexer(
        knowledge_dir=tmp_path,
        store=store,
        chunker=chunker,
        context_generator=context_gen,
        embedder_factory=factory,
        signature=sig_v1,
        max_document_bytes=10_000,
    ).run(dry_run=True)
    assert dry_report.dry_run is True
    assert dry_report.indexed == ["alpha.md", "beta.md"]
    assert dry_report.unchanged == []
    assert dry_report.removed == []
    assert dry_report.index_version == 0
    assert factory_calls == 0
    assert context_gen.calls == []
    assert store.replaced == []

    first_report = Indexer(
        knowledge_dir=tmp_path,
        store=store,
        chunker=chunker,
        context_generator=context_gen,
        embedder_factory=factory,
        signature=sig_v1,
        max_document_bytes=10_000,
    ).run()
    assert first_report.indexed == ["alpha.md", "beta.md"]
    assert first_report.unchanged == []
    assert first_report.removed == []
    assert first_report.failed == []
    assert first_report.index_version == 2
    assert factory_calls == 1
    first_chunk_content = store.records["alpha.md"].chunks[0].content
    assert embedder.calls[0][0] == (
        f"Context for {first_chunk_content[:24]}\n\n{first_chunk_content}"
    )

    second_embedder_calls = 0

    def unused_factory() -> FakeEmbedder:
        nonlocal second_embedder_calls
        second_embedder_calls += 1
        return FakeEmbedder()

    second_context = FakeContextGenerator(signature="fake:v1")
    second_report = Indexer(
        knowledge_dir=tmp_path,
        store=store,
        chunker=chunker,
        context_generator=second_context,
        embedder_factory=unused_factory,
        signature=sig_v1,
        max_document_bytes=10_000,
    ).run()
    assert second_report.indexed == []
    assert second_report.unchanged == ["alpha.md", "beta.md"]
    assert second_report.index_version == 2
    assert second_embedder_calls == 0
    assert second_context.calls == []

    (tmp_path / "alpha.md").write_bytes(
        make_markdown(title="Alpha", asset="ALPHA", body="# Intro\n\nAlpha updated.")
    )
    (tmp_path / "beta.md").unlink()
    third_report = Indexer(
        knowledge_dir=tmp_path,
        store=store,
        chunker=chunker,
        context_generator=context_gen,
        embedder_factory=factory,
        signature=sig_v1,
        max_document_bytes=10_000,
    ).run()
    assert third_report.indexed == ["alpha.md"]
    assert third_report.removed == ["beta.md"]
    assert third_report.index_version == 4

    sig_v2 = pipeline_signature(chunker.signature, "bge-m3", "rev1", "fake:v2")
    fourth_report = Indexer(
        knowledge_dir=tmp_path,
        store=store,
        chunker=chunker,
        context_generator=FakeContextGenerator(signature="fake:v2"),
        embedder_factory=factory,
        signature=sig_v2,
        max_document_bytes=10_000,
    ).run()
    assert fourth_report.indexed == ["alpha.md"]
    assert fourth_report.unchanged == []
    assert fourth_report.index_version == 5


def test_indexer_empty_folder_lock_fatal_nonfatal_and_dimension_guards(
    tmp_path: Path,
) -> None:
    chunker = MarkdownChunker(chunk_characters=400, chunk_overlap=50)
    sig = pipeline_signature(chunker.signature, "bge-m3", "rev1", "none")

    locked_store = FakeIndexStore(lock_available=False)
    with pytest.raises(IndexingAborted, match="lock"):
        Indexer(
            knowledge_dir=tmp_path,
            store=locked_store,
            chunker=chunker,
            context_generator=NoContextGenerator(),
            embedder_factory=FakeEmbedder,
            signature=sig,
            max_document_bytes=10_000,
        ).run()

    empty_store = FakeIndexStore()
    empty_ok = Indexer(
        knowledge_dir=tmp_path,
        store=empty_store,
        chunker=chunker,
        context_generator=NoContextGenerator(),
        embedder_factory=FakeEmbedder,
        signature=sig,
        max_document_bytes=10_000,
    ).run()
    assert empty_ok.indexed == []
    assert empty_ok.removed == []

    populated_store = FakeIndexStore()
    populated_store.documents["stale.md"] = StoredDocument(
        doc_id=uuid.uuid4(),
        source_path="stale.md",
        content_hash=b"\x01" * 32,
        pipeline_signature=sig,
    )
    with pytest.raises(IndexingAborted, match="--allow-empty"):
        Indexer(
            knowledge_dir=tmp_path,
            store=populated_store,
            chunker=chunker,
            context_generator=NoContextGenerator(),
            embedder_factory=FakeEmbedder,
            signature=sig,
            max_document_bytes=10_000,
        ).run(allow_empty=False)

    cleared = Indexer(
        knowledge_dir=tmp_path,
        store=populated_store,
        chunker=chunker,
        context_generator=NoContextGenerator(),
        embedder_factory=FakeEmbedder,
        signature=sig,
        max_document_bytes=10_000,
    ).run(allow_empty=True)
    assert cleared.removed == ["stale.md"]
    assert populated_store.documents == {}

    (tmp_path / "good.md").write_bytes(make_markdown(title="Good"))
    (tmp_path / "bad_prefix.md").write_bytes(make_markdown(title="BadPrefix"))

    def non_fatal_on_bad(document_text: str, chunk_text: str) -> str | None:
        if "BadPrefix" in document_text:
            raise GeminiError(GeminiErrorKind.SERVER, "temporary outage")
        return "Valid prefix"

    non_fatal_store = FakeIndexStore()
    non_fatal_report = Indexer(
        knowledge_dir=tmp_path,
        store=non_fatal_store,
        chunker=chunker,
        context_generator=FakeContextGenerator(handler=non_fatal_on_bad),
        embedder_factory=FakeEmbedder,
        signature=sig,
        max_document_bytes=10_000,
    ).run()
    assert non_fatal_report.indexed == ["good.md"]
    assert [path for path, _reason in non_fatal_report.failed] == ["bad_prefix.md"]
    assert "bad_prefix.md" not in non_fatal_store.documents

    def fatal_error(document_text: str, chunk_text: str) -> str | None:
        raise GeminiError(GeminiErrorKind.QUOTA_EXHAUSTED, "daily quota reached")

    fatal_store = FakeIndexStore()
    fatal_store.documents["keep_on_abort.md"] = StoredDocument(
        doc_id=uuid.uuid4(),
        source_path="keep_on_abort.md",
        content_hash=b"\x02" * 32,
        pipeline_signature=sig,
    )
    with pytest.raises(IndexingAborted, match="quota_exhausted"):
        Indexer(
            knowledge_dir=tmp_path,
            store=fatal_store,
            chunker=chunker,
            context_generator=FakeContextGenerator(handler=fatal_error),
            embedder_factory=FakeEmbedder,
            signature=sig,
            max_document_bytes=10_000,
        ).run()
    assert "keep_on_abort.md" in fatal_store.documents

    with pytest.raises(IndexingAborted, match="dimensions"):
        Indexer(
            knowledge_dir=tmp_path,
            store=FakeIndexStore(),
            chunker=chunker,
            context_generator=NoContextGenerator(),
            embedder_factory=lambda: FakeEmbedder(dimension=512),
            signature=sig,
            max_document_bytes=10_000,
        ).run()


def test_cli_context_generator_selection_and_exit_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    with ExitStack() as resources:
        blocked = rag_cli._context_generator(
            IndexingSettings(
                database_class=DatabaseClass.REAL,
                billing_tier=BillingTier.FREE,
                gemini_api_key="test-key",
            ),
            resources,
        )
        assert isinstance(blocked, NoContextGenerator)

        caplog.clear()
        with caplog.at_level("WARNING", logger="ml_worker.rag"):
            opted_in = rag_cli._context_generator(
                IndexingSettings(
                    database_class=DatabaseClass.REAL,
                    billing_tier=BillingTier.FREE,
                    allow_free_tier_on_real=True,
                    gemini_api_key="test-key",
                ),
                resources,
            )
        assert isinstance(opted_in, GeminiContextGenerator)
        assert FREE_TIER_ON_REAL_OPT_IN_WARNING in caplog.text

        no_key = rag_cli._context_generator(
            IndexingSettings(
                database_class=DatabaseClass.REAL,
                billing_tier=BillingTier.PAID,
                gemini_api_key="",
            ),
            resources,
        )
        assert isinstance(no_key, NoContextGenerator)

        enabled = rag_cli._context_generator(
            IndexingSettings(
                database_class=DatabaseClass.REAL,
                billing_tier=BillingTier.PAID,
                gemini_api_key="test-key",
            ),
            resources,
        )
        assert isinstance(enabled, GeminiContextGenerator)

    monkeypatch.setenv("RAG_CHUNK_CHARACTERS", "99999")
    assert rag_cli.main([]) == rag_cli.EXIT_ABORTED

    (tmp_path / "valid.md").write_bytes(make_markdown(title="Valid"))
    (tmp_path / "broken.md").write_bytes(b"no front matter")
    monkeypatch.setenv("RAG_CHUNK_CHARACTERS", "400")
    monkeypatch.setenv("RAG_CHUNK_OVERLAP", "50")
    monkeypatch.setenv("RAG_KNOWLEDGE_DIR", str(tmp_path))
    monkeypatch.setenv("RAG_DATABASE_CLASS", "real")
    monkeypatch.setenv("RAG_LLM_BILLING_TIER", "free")
    monkeypatch.setenv("GEMINI_API_KEY", "")

    class FakeCloseableStore(FakeIndexStore):
        def close(self) -> None:
            pass

    store_instance = FakeCloseableStore()
    monkeypatch.setattr(
        rag_cli.PostgresIndexStore,
        "connect",
        classmethod(lambda cls, conninfo: store_instance),
    )
    monkeypatch.setattr(
        rag_cli.SentenceTransformerEmbedder,
        "from_settings",
        classmethod(lambda cls, settings: FakeEmbedder()),
    )

    exit_with_failure = rag_cli.main(["--dry-run"])
    assert exit_with_failure == rag_cli.EXIT_DOCUMENTS_FAILED
    output = capsys.readouterr().out
    assert "would index: 1" in output
    assert "failed: 1" in output

    (tmp_path / "broken.md").unlink()
    exit_ok = rag_cli.main([])
    assert exit_ok == rag_cli.EXIT_OK
    ok_output = capsys.readouterr().out
    assert "indexed: 1" in ok_output
    assert "failed: 0" in ok_output
    assert store_instance.version == 1


def test_vector_literal_validation() -> None:
    literal = vector_literal(unit_vector(0))
    assert literal.startswith("[1.0,0.0,")
    assert literal.endswith("]")

    with pytest.raises(IndexStoreError, match="dimensions"):
        vector_literal([0.0] * (EMBEDDING_DIMENSION - 1))

    for bad_value in (math.nan, math.inf, -math.inf):
        vector = unit_vector(0)
        vector[10] = bad_value
        with pytest.raises(IndexStoreError, match="finite"):
            vector_literal(vector)


def database_test_url() -> str | None:
    url = os.environ.get("ML_TEST_DATABASE_URL") or os.environ.get("DATABASE_URL")
    if url:
        return url
    if os.environ.get("REQUIRE_DB") == "1":
        pytest.fail(
            "ML_TEST_DATABASE_URL or DATABASE_URL must be set when REQUIRE_DB=1"
        )
    return None


@contextmanager
def temporary_indexing_database(
    apply_migration: bool = True,
) -> Iterator[tuple[str, psycopg.Connection[tuple[object, ...]]]]:
    admin_url = database_test_url()
    if admin_url is None:
        pytest.skip("database URL is not configured")
    database_name = f"rag_index_test_{uuid.uuid4().hex[:16]}"
    with psycopg.connect(admin_url, autocommit=True) as admin_connection:
        admin_connection.execute(f'CREATE DATABASE "{database_name}"')
    try:
        connection_info = psycopg.conninfo.conninfo_to_dict(admin_url)
        connection_info["dbname"] = database_name
        test_url = psycopg.conninfo.make_conninfo(**connection_info)
        with psycopg.connect(test_url, autocommit=True) as connection:
            if apply_migration:
                connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
                connection.execute((MIGRATIONS_DIR / "0012_rag.sql").read_text("utf-8"))
            yield test_url, connection
    finally:
        with psycopg.connect(admin_url, autocommit=True) as admin_connection:
            admin_connection.execute(
                f'DROP DATABASE IF EXISTS "{database_name}" WITH (FORCE)'
            )


def make_document_record(
    source_path: str = "thesis/btc.md",
    title: str = "Bitcoin Thesis",
    doc_type: str = "thesis",
    asset: str | None = "BTC",
    written_at: datetime | None = None,
    content_hash: bytes | None = None,
    signature: bytes | None = None,
    chunks: Sequence[ChunkRecord] | None = None,
) -> DocumentRecord:
    return DocumentRecord(
        source_path=source_path,
        title=title,
        doc_type=doc_type,
        asset=asset,
        written_at=written_at or utc_moment(2026, 3, 1, 16, 59),
        content_hash=content_hash or (b"\x11" * 32),
        pipeline_signature=signature or (b"\x22" * 32),
        chunks=chunks
        if chunks is not None
        else [
            ChunkRecord(
                ord=0,
                section="Supply",
                content="Halving lowers new supply issuance.",
                context_prefix="Bitcoin thesis on supply.",
                embedding=unit_vector(0),
            ),
            ChunkRecord(
                ord=1,
                section="Risks",
                content="Token unlock schedule and macro liquidity risk.",
                context_prefix="Bitcoin thesis on risk.",
                embedding=unit_vector(1),
            ),
        ],
    )


def test_postgres_index_store_upsert_cascade_lock_and_rollback() -> None:
    with temporary_indexing_database() as (test_url, connection):
        first_store = PostgresIndexStore.connect(test_url)
        second_store = PostgresIndexStore.connect(test_url)
        try:
            assert first_store.try_lock() is True
            assert second_store.try_lock() is False
            assert first_store.current_version() == 0

            version_one = first_store.replace_document(make_document_record())
            assert version_one == 1
            stored_after_first = first_store.stored_documents()
            original_doc_id = stored_after_first["thesis/btc.md"].doc_id

            chunk_count_first = connection.execute(
                "SELECT count(*) FROM rag_chunks WHERE doc_id = %s",
                (original_doc_id,),
            ).fetchone()
            assert chunk_count_first == (2,)

            updated_record = make_document_record(
                title="Bitcoin Thesis Revised",
                content_hash=b"\x33" * 32,
                chunks=[
                    ChunkRecord(
                        ord=0,
                        section="Updated",
                        content="Single updated chunk.",
                        context_prefix=None,
                        embedding=unit_vector(2),
                    )
                ],
            )
            version_two = first_store.replace_document(updated_record)
            assert version_two == 2
            stored_after_second = first_store.stored_documents()
            assert stored_after_second["thesis/btc.md"].doc_id == original_doc_id
            assert stored_after_second["thesis/btc.md"].content_hash == b"\x33" * 32

            remaining_chunks = connection.execute(
                "SELECT ord, section, content FROM rag_chunks WHERE doc_id = %s",
                (original_doc_id,),
            ).fetchall()
            assert remaining_chunks == [(0, "Updated", "Single updated chunk.")]

            broken_record = make_document_record(
                title="Should Roll Back",
                content_hash=b"\x44" * 32,
                chunks=[
                    ChunkRecord(
                        ord=0,
                        section="First",
                        content="Valid first chunk.",
                        context_prefix=None,
                        embedding=unit_vector(3),
                    ),
                    ChunkRecord(
                        ord=0,
                        section="DuplicateOrd",
                        content="Duplicate ord violates unique constraint.",
                        context_prefix=None,
                        embedding=unit_vector(4),
                    ),
                ],
            )
            with pytest.raises(IndexStoreError):
                first_store.replace_document(broken_record)

            assert first_store.current_version() == 2
            assert first_store.stored_documents()["thesis/btc.md"].content_hash == (
                b"\x33" * 32
            )
            chunks_after_rollback = connection.execute(
                "SELECT ord, section, content FROM rag_chunks WHERE doc_id = %s",
                (original_doc_id,),
            ).fetchall()
            assert chunks_after_rollback == [(0, "Updated", "Single updated chunk.")]

            version_three = first_store.delete_document(original_doc_id)
            assert version_three == 3
            assert first_store.stored_documents() == {}
            orphan_chunks = connection.execute(
                "SELECT count(*) FROM rag_chunks WHERE doc_id = %s",
                (original_doc_id,),
            ).fetchone()
            assert orphan_chunks == (0,)
        finally:
            first_store.close()
            assert second_store.try_lock() is True
            second_store.close()


def test_postgres_index_store_wraps_database_errors_as_index_store_error() -> None:
    with temporary_indexing_database(apply_migration=False) as (test_url, _connection):
        store = PostgresIndexStore.connect(test_url)
        try:
            with pytest.raises(IndexStoreError):
                store.stored_documents()
            with pytest.raises(IndexStoreError):
                store.current_version()
            with pytest.raises(IndexStoreError):
                store.replace_document(make_document_record())
            with pytest.raises(IndexStoreError):
                store.delete_document(uuid.uuid4())
        finally:
            store.close()


def test_migration_0012_constraints_bm25_and_hnsw_indexes() -> None:
    with temporary_indexing_database() as (test_url, connection):
        with pytest.raises(psycopg.Error):
            connection.execute(
                "INSERT INTO rag_index_state (singleton, version) VALUES (FALSE, 0)"
            )
        with pytest.raises(psycopg.Error):
            connection.execute(
                "INSERT INTO rag_index_state (singleton, version) VALUES (TRUE, 0)"
            )
        with pytest.raises(psycopg.Error):
            connection.execute("UPDATE rag_index_state SET version = -1")

        valid_doc_id = uuid.uuid4()
        connection.execute(
            """
            INSERT INTO rag_documents (
              doc_id, source_path, title, doc_type, asset, written_at,
              content_hash, pipeline_signature, chunk_count, index_version
            )
            VALUES (%s, 'doc.md', 'Valid', 'thesis', 'BTC', now(), %s, %s, 1, 1)
            """,
            (valid_doc_id, b"\x01" * 32, b"\x02" * 32),
        )

        invalid_doc_statements = [
            (
                "INSERT INTO rag_documents (doc_id, source_path, title, doc_type, written_at, content_hash, pipeline_signature, chunk_count, index_version) VALUES (%s, 'bad_type.md', 'T', 'unknown', now(), %s, %s, 1, 1)",
                (uuid.uuid4(), b"\x01" * 32, b"\x02" * 32),
            ),
            (
                "INSERT INTO rag_documents (doc_id, source_path, title, doc_type, written_at, content_hash, pipeline_signature, chunk_count, index_version) VALUES (%s, %s, 'T', 'thesis', now(), %s, %s, 1, 1)",
                (uuid.uuid4(), "a" * 513, b"\x01" * 32, b"\x02" * 32),
            ),
            (
                "INSERT INTO rag_documents (doc_id, source_path, title, doc_type, written_at, content_hash, pipeline_signature, chunk_count, index_version) VALUES (%s, 'short_hash.md', 'T', 'thesis', now(), %s, %s, 1, 1)",
                (uuid.uuid4(), b"\x01" * 31, b"\x02" * 32),
            ),
            (
                "INSERT INTO rag_documents (doc_id, source_path, title, doc_type, written_at, content_hash, pipeline_signature, chunk_count, index_version) VALUES (%s, 'zero_ver.md', 'T', 'thesis', now(), %s, %s, 1, 0)",
                (uuid.uuid4(), b"\x01" * 32, b"\x02" * 32),
            ),
        ]
        for statement, params in invalid_doc_statements:
            with pytest.raises(psycopg.Error):
                connection.execute(statement, params)

        invalid_chunk_statements = [
            (
                "INSERT INTO rag_chunks (chunk_id, doc_id, ord, section, content, context_prefix, embedding) VALUES (%s, %s, 0, 'S', '   ', NULL, %s::vector)",
                (uuid.uuid4(), valid_doc_id, vector_literal(unit_vector(0))),
            ),
            (
                "INSERT INTO rag_chunks (chunk_id, doc_id, ord, section, content, context_prefix, embedding) VALUES (%s, %s, 0, 'S', %s, NULL, %s::vector)",
                (
                    uuid.uuid4(),
                    valid_doc_id,
                    "x" * 8001,
                    vector_literal(unit_vector(0)),
                ),
            ),
            (
                "INSERT INTO rag_chunks (chunk_id, doc_id, ord, section, content, context_prefix, embedding) VALUES (%s, %s, 0, 'S', 'ok', %s, %s::vector)",
                (
                    uuid.uuid4(),
                    valid_doc_id,
                    "p" * 1001,
                    vector_literal(unit_vector(0)),
                ),
            ),
            (
                "INSERT INTO rag_chunks (chunk_id, doc_id, ord, section, content, context_prefix, embedding) VALUES (%s, %s, 0, 'S', 'ok', NULL, NULL)",
                (uuid.uuid4(), valid_doc_id),
            ),
        ]
        for statement, params in invalid_chunk_statements:
            with pytest.raises(psycopg.Error):
                connection.execute(statement, params)

        store = PostgresIndexStore.connect(test_url)
        try:
            store.replace_document(
                make_document_record(
                    source_path="search/notes.md",
                    chunks=[
                        ChunkRecord(
                            ord=0,
                            section="Supply",
                            content="Bitcoin halving cuts block subsidy.",
                            context_prefix="Supply dynamics.",
                            embedding=unit_vector(0),
                        ),
                        ChunkRecord(
                            ord=1,
                            section="Risks",
                            content="Token unlock suplai besar menekan harga jangka pendek.",
                            context_prefix="Risiko unlock suplai.",
                            embedding=unit_vector(1),
                        ),
                    ],
                )
            )
        finally:
            store.close()

        bm25_rows = connection.execute(
            """
            SELECT section, paradedb.score(chunk_id) AS score
            FROM rag_chunks
            WHERE content ||| 'unlock suplai'
            ORDER BY score DESC
            """
        ).fetchall()
        assert len(bm25_rows) == 1
        assert bm25_rows[0][0] == "Risks"

        bm25_plan = "\n".join(
            str(row[0])
            for row in connection.execute(
                """
                EXPLAIN SELECT chunk_id
                FROM rag_chunks
                WHERE content ||| 'unlock suplai'
                """
            ).fetchall()
        )
        assert "rag_chunks_bm25" in bm25_plan

        connection.execute("SET enable_seqscan = off")
        try:
            hnsw_rows = connection.execute(
                """
                SELECT section
                FROM rag_chunks
                ORDER BY embedding <=> %s::vector
                LIMIT 1
                """,
                (vector_literal(unit_vector(1)),),
            ).fetchall()
            assert hnsw_rows == [("Risks",)]

            hnsw_plan = "\n".join(
                str(row[0])
                for row in connection.execute(
                    """
                    EXPLAIN SELECT chunk_id
                    FROM rag_chunks
                    ORDER BY embedding <=> %s::vector
                    LIMIT 1
                    """,
                    (vector_literal(unit_vector(1)),),
                ).fetchall()
            )
            assert "rag_chunks_embedding_hnsw" in hnsw_plan
        finally:
            connection.execute("SET enable_seqscan = on")


def test_end_to_end_indexer_with_postgres_store_and_ledger_ml_role(
    tmp_path: Path,
) -> None:
    with temporary_indexing_database() as (test_url, connection):
        connection.execute((MIGRATIONS_DIR / "0013_rag_query.sql").read_text("utf-8"))
        role_name = f"ledger_ml_test_{uuid.uuid4().hex[:10]}"
        role_password = f"pw_{uuid.uuid4().hex}"
        db_name = psycopg.conninfo.conninfo_to_dict(test_url)["dbname"]
        assert isinstance(db_name, str)
        connection.execute(
            sql.SQL(
                "CREATE ROLE {} LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT PASSWORD {}"
            ).format(sql.Identifier(role_name), sql.Literal(role_password))
        )
        try:
            connection.execute(
                f'GRANT CONNECT ON DATABASE "{db_name}" TO "{role_name}"'
            )
            connection.execute(f'GRANT USAGE ON SCHEMA public TO "{role_name}"')
            connection.execute(
                f'GRANT SELECT, UPDATE ON TABLE rag_index_state TO "{role_name}"'
            )
            connection.execute(
                f'GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE rag_documents TO "{role_name}"'
            )
            connection.execute(
                f'GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE rag_chunks TO "{role_name}"'
            )

            ml_info = psycopg.conninfo.conninfo_to_dict(test_url)
            ml_info["user"] = role_name
            ml_info["password"] = role_password
            ml_url = psycopg.conninfo.make_conninfo(**ml_info)

            (tmp_path / "thesis.md").write_bytes(
                make_markdown(
                    title="ETH Thesis", asset="eth", body="# ETH\n\nStaking yield."
                )
            )
            chunker = MarkdownChunker(chunk_characters=400, chunk_overlap=50)
            sig = pipeline_signature(chunker.signature, "fake-bge", "rev1", "none")

            store = PostgresIndexStore.connect(ml_url)
            try:
                report = Indexer(
                    knowledge_dir=tmp_path,
                    store=store,
                    chunker=chunker,
                    context_generator=NoContextGenerator(),
                    embedder_factory=FakeEmbedder,
                    signature=sig,
                    max_document_bytes=10_000,
                ).run()
                assert report.indexed == ["thesis.md"]
                assert report.index_version == 1
                assert "thesis.md" in store.stored_documents()
            finally:
                store.close()
        finally:
            connection.execute(
                f'REVOKE ALL PRIVILEGES ON ALL TABLES IN SCHEMA public FROM "{role_name}"'
            )
            connection.execute(f'REVOKE USAGE ON SCHEMA public FROM "{role_name}"')
            connection.execute(
                f'REVOKE CONNECT ON DATABASE "{db_name}" FROM "{role_name}"'
            )
            connection.execute(f'DROP ROLE IF EXISTS "{role_name}"')
