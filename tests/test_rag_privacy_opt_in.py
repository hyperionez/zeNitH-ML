import argparse
import json
import logging
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import httpx
import pytest

from ml_worker import __main__ as worker_main
from ml_worker.config import ConfigurationError, IndexingSettings, QuerySettings
from ml_worker.rag import __main__ as rag_indexing_main
from ml_worker.rag.context_prefix import GeminiContextGenerator, NoContextGenerator
from ml_worker.rag.privacy import (
    FREE_TIER_ON_REAL_DATABASE,
    FREE_TIER_ON_REAL_OPT_IN_WARNING,
    BillingTier,
    DatabaseClass,
    free_tier_on_real_opted_in,
    llm_privacy_block_reason,
)
from ml_worker.rag.rewrite import GeminiQueryRewriter, RelaxingRewriter
from rag_eval import __main__ as rag_eval_main
from rag_eval.variants import IndexKind

ALL_PRIVACY_COMBINATIONS = [
    (DatabaseClass.REAL, BillingTier.FREE, False, FREE_TIER_ON_REAL_DATABASE, False),
    (DatabaseClass.REAL, BillingTier.FREE, True, None, True),
    (DatabaseClass.REAL, BillingTier.PAID, False, None, False),
    (DatabaseClass.REAL, BillingTier.PAID, True, None, False),
    (DatabaseClass.DEMO, BillingTier.FREE, False, None, False),
    (DatabaseClass.DEMO, BillingTier.FREE, True, None, False),
    (DatabaseClass.DEMO, BillingTier.PAID, False, None, False),
    (DatabaseClass.DEMO, BillingTier.PAID, True, None, False),
]

INVALID_BOOLEAN_VALUES = [
    "TRUE",
    "True",
    "FALSE",
    "False",
    "1",
    "0",
    "yes",
    "no",
    "on",
    "off",
    " ",
    "\t",
    "\n",
    " true",
    "true ",
    " false",
    "false ",
]


def _opt_in_warning_count(records: list[logging.LogRecord]) -> int:
    return sum(
        1
        for record in records
        if record.levelno == logging.WARNING
        and FREE_TIER_ON_REAL_OPT_IN_WARNING in record.getMessage()
    )


def _create_eval_answer_fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    corpus_path = tmp_path / "corpus.jsonl"
    questions_path = tmp_path / "questions.jsonl"
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    corpus_row = {
        "source_path": "thesis/btc.md",
        "title": "BTC Cycle Thesis",
        "doc_type": "thesis",
        "asset": "BTC",
        "written_at": "2026-03-01",
        "body": "Bitcoin halving reduces new supply issuance over the cycle.",
        "sources": [],
    }
    corpus_path.write_text(
        json.dumps(corpus_row) + "\n", encoding="utf-8", newline="\n"
    )

    question_row = {
        "id": "q-1",
        "question": "What does the BTC thesis say about halving?",
        "as_of": "2026-06-01T00:00:00Z",
        "doc_types": ["thesis"],
        "asset": "BTC",
        "category": "single_fact",
        "evidence": [
            {
                "source_path": "thesis/btc.md",
                "quote": "Bitcoin halving reduces new supply issuance",
            }
        ],
        "reference_answer": "Halving reduces new supply issuance.",
    }
    questions_path.write_text(
        json.dumps(question_row) + "\n", encoding="utf-8", newline="\n"
    )

    retrieval_row = {
        "variant": "A",
        "question_id": "q-1",
        "status": "ok",
        "ranked": [
            {
                "title": "BTC Cycle Thesis",
                "written_at": "2026-03-01",
                "doc_type": "thesis",
                "section": "",
                "content": "Bitcoin halving reduces new supply issuance over the cycle.",
            }
        ],
    }
    (run_dir / "retrieval.jsonl").write_text(
        json.dumps(retrieval_row) + "\n", encoding="utf-8", newline="\n"
    )

    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps({"run_id": "run"}) + "\n", encoding="utf-8", newline="\n"
    )
    return corpus_path, questions_path, run_dir, manifest_path


def _make_fake_gemini_http_client() -> httpx.Client:
    call_counter = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_counter["count"] += 1
        if call_counter["count"] % 2 == 1:
            reply_text = "According to BTC Cycle Thesis (2026-03-01), halving reduces new supply."
        else:
            reply_text = json.dumps(
                {
                    "correct": True,
                    "grounded": True,
                    "reason": "Matches the reference answer.",
                }
            )
        payload = {"candidates": [{"content": {"parts": [{"text": reply_text}]}}]}
        return httpx.Response(200, json=payload)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_allow_free_tier_on_real_defaults_and_exact_parsing() -> None:
    assert IndexingSettings().allow_free_tier_on_real is False
    assert QuerySettings().allow_free_tier_on_real is False

    for settings_cls in (IndexingSettings, QuerySettings):
        assert settings_cls.from_environment({}).allow_free_tier_on_real is False
        assert (
            settings_cls.from_environment(
                {"RAG_ALLOW_FREE_TIER_ON_REAL": ""}
            ).allow_free_tier_on_real
            is False
        )
        assert (
            settings_cls.from_environment(
                {"RAG_ALLOW_FREE_TIER_ON_REAL": "false"}
            ).allow_free_tier_on_real
            is False
        )
        assert (
            settings_cls.from_environment(
                {"RAG_ALLOW_FREE_TIER_ON_REAL": "true"}
            ).allow_free_tier_on_real
            is True
        )


@pytest.mark.parametrize("settings_cls", [IndexingSettings, QuerySettings])
@pytest.mark.parametrize("raw_value", INVALID_BOOLEAN_VALUES)
def test_allow_free_tier_on_real_rejects_non_exact_values(
    settings_cls: type[IndexingSettings] | type[QuerySettings],
    raw_value: str,
) -> None:
    with pytest.raises(
        ConfigurationError,
        match=r"^RAG_ALLOW_FREE_TIER_ON_REAL must be true or false$",
    ):
        settings_cls.from_environment({"RAG_ALLOW_FREE_TIER_ON_REAL": raw_value})


@pytest.mark.parametrize(
    (
        "database_class",
        "billing_tier",
        "allow_free_tier_on_real",
        "expected_reason",
        "expected_opted_in",
    ),
    ALL_PRIVACY_COMBINATIONS,
)
def test_privacy_guard_full_2x2x2_matrix(
    database_class: DatabaseClass,
    billing_tier: BillingTier,
    allow_free_tier_on_real: bool,
    expected_reason: str | None,
    expected_opted_in: bool,
) -> None:
    assert (
        llm_privacy_block_reason(
            database_class,
            billing_tier,
            allow_free_tier_on_real=allow_free_tier_on_real,
        )
        == expected_reason
    )
    assert (
        free_tier_on_real_opted_in(
            database_class,
            billing_tier,
            allow_free_tier_on_real=allow_free_tier_on_real,
        )
        is expected_opted_in
    )


def test_privacy_guard_legacy_caller_and_keyword_only_contract() -> None:
    assert (
        llm_privacy_block_reason(DatabaseClass.REAL, BillingTier.FREE)
        == FREE_TIER_ON_REAL_DATABASE
    )
    assert llm_privacy_block_reason(DatabaseClass.REAL, BillingTier.PAID) is None
    assert llm_privacy_block_reason(DatabaseClass.DEMO, BillingTier.FREE) is None
    assert llm_privacy_block_reason(DatabaseClass.DEMO, BillingTier.PAID) is None

    positional_call: Any = llm_privacy_block_reason
    with pytest.raises(TypeError):
        positional_call(DatabaseClass.REAL, BillingTier.FREE, True)

    unknown_call: Any = llm_privacy_block_reason
    with pytest.raises(ValueError, match="unknown database class or billing tier"):
        unknown_call("staging", BillingTier.FREE)
    with pytest.raises(ValueError, match="unknown database class or billing tier"):
        unknown_call("real", BillingTier.FREE)
    with pytest.raises(ValueError, match="unknown database class or billing tier"):
        unknown_call(DatabaseClass.REAL, "free")
    with pytest.raises(TypeError, match="allow_free_tier_on_real must be a bool"):
        unknown_call(
            DatabaseClass.REAL, BillingTier.FREE, allow_free_tier_on_real="true"
        )

    opted_in_call: Any = free_tier_on_real_opted_in
    with pytest.raises(ValueError, match="unknown database class or billing tier"):
        opted_in_call("real", BillingTier.FREE, allow_free_tier_on_real=True)
    with pytest.raises(TypeError, match="allow_free_tier_on_real must be a bool"):
        opted_in_call(DatabaseClass.REAL, BillingTier.FREE, allow_free_tier_on_real=1)

    for settings_cls in (IndexingSettings, QuerySettings):
        bad_constructor: Any = settings_cls
        with pytest.raises(
            ConfigurationError,
            match=r"^RAG_ALLOW_FREE_TIER_ON_REAL must be true or false$",
        ):
            bad_constructor(allow_free_tier_on_real="true")

    assert (
        FREE_TIER_ON_REAL_OPT_IN_WARNING
        == "Gemini free tier on the real ledger: owner opt-in, "
        "Google may review and train on the text sent"
    )


@pytest.mark.parametrize(
    (
        "database_class",
        "billing_tier",
        "allow_free_tier_on_real",
        "expected_reason",
        "expected_opted_in",
    ),
    ALL_PRIVACY_COMBINATIONS,
)
def test_ml_worker_rewriter_matrix_and_warning_behavior(
    database_class: DatabaseClass,
    billing_tier: BillingTier,
    allow_free_tier_on_real: bool,
    expected_reason: str | None,
    expected_opted_in: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = QuerySettings(
        database_class=database_class,
        billing_tier=billing_tier,
        allow_free_tier_on_real=allow_free_tier_on_real,
        gemini_api_key="fake-test-key",
    )
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING, logger="ml_worker"),
        ExitStack() as resources,
    ):
        rewriter = worker_main._rewriter(settings, resources)

    if expected_reason is not None:
        assert isinstance(rewriter, RelaxingRewriter)
    else:
        assert isinstance(rewriter, GeminiQueryRewriter)
    assert _opt_in_warning_count(caplog.records) == (1 if expected_opted_in else 0)


def test_ml_worker_rewriter_empty_key_does_not_log_opt_in_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = QuerySettings.from_environment(
        {
            "RAG_DATABASE_CLASS": "real",
            "RAG_LLM_BILLING_TIER": "free",
            "RAG_ALLOW_FREE_TIER_ON_REAL": "true",
            "GEMINI_API_KEY": "",
        }
    )
    with (
        caplog.at_level(logging.WARNING, logger="ml_worker"),
        ExitStack() as resources,
    ):
        rewriter = worker_main._rewriter(settings, resources)

    assert isinstance(rewriter, RelaxingRewriter)
    assert _opt_in_warning_count(caplog.records) == 0


@pytest.mark.parametrize(
    (
        "database_class",
        "billing_tier",
        "allow_free_tier_on_real",
        "expected_reason",
        "expected_opted_in",
    ),
    ALL_PRIVACY_COMBINATIONS,
)
def test_rag_indexer_context_generator_matrix_and_warning_behavior(
    database_class: DatabaseClass,
    billing_tier: BillingTier,
    allow_free_tier_on_real: bool,
    expected_reason: str | None,
    expected_opted_in: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = IndexingSettings(
        database_class=database_class,
        billing_tier=billing_tier,
        allow_free_tier_on_real=allow_free_tier_on_real,
        gemini_api_key="fake-test-key",
    )
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING, logger="ml_worker.rag"),
        ExitStack() as resources,
    ):
        generator = rag_indexing_main._context_generator(settings, resources)

    if expected_reason is not None:
        assert isinstance(generator, NoContextGenerator)
    else:
        assert isinstance(generator, GeminiContextGenerator)
    assert _opt_in_warning_count(caplog.records) == (1 if expected_opted_in else 0)


def test_rag_indexer_context_generator_empty_key_does_not_log_opt_in_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = IndexingSettings.from_environment(
        {
            "RAG_DATABASE_CLASS": "real",
            "RAG_LLM_BILLING_TIER": "free",
            "RAG_ALLOW_FREE_TIER_ON_REAL": "true",
            "GEMINI_API_KEY": "",
        }
    )
    with (
        caplog.at_level(logging.WARNING, logger="ml_worker.rag"),
        ExitStack() as resources,
    ):
        generator = rag_indexing_main._context_generator(settings, resources)

    assert isinstance(generator, NoContextGenerator)
    assert _opt_in_warning_count(caplog.records) == 0


@pytest.mark.parametrize(
    (
        "database_class",
        "billing_tier",
        "allow_free_tier_on_real",
        "expected_reason",
        "expected_opted_in",
    ),
    ALL_PRIVACY_COMBINATIONS,
)
def test_rag_eval_context_generator_matrix_and_warning_behavior(
    database_class: DatabaseClass,
    billing_tier: BillingTier,
    allow_free_tier_on_real: bool,
    expected_reason: str | None,
    expected_opted_in: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = IndexingSettings(
        database_class=database_class,
        billing_tier=billing_tier,
        allow_free_tier_on_real=allow_free_tier_on_real,
        gemini_api_key="fake-test-key",
    )
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING, logger="rag_eval"),
        ExitStack() as resources,
    ):
        if expected_reason is not None:
            with pytest.raises(rag_eval_main.EvalAborted, match=expected_reason):
                rag_eval_main._context_generator(IndexKind.PREFIX, settings, resources)
        else:
            generator = rag_eval_main._context_generator(
                IndexKind.PREFIX, settings, resources
            )
            assert isinstance(generator, GeminiContextGenerator)

    assert _opt_in_warning_count(caplog.records) == (1 if expected_opted_in else 0)


def test_rag_eval_context_generator_empty_key_and_plain_index_do_not_warn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    empty_key_settings = IndexingSettings.from_environment(
        {
            "RAG_DATABASE_CLASS": "real",
            "RAG_LLM_BILLING_TIER": "free",
            "RAG_ALLOW_FREE_TIER_ON_REAL": "true",
            "GEMINI_API_KEY": "",
        }
    )
    with (
        caplog.at_level(logging.WARNING, logger="rag_eval"),
        ExitStack() as resources,
        pytest.raises(rag_eval_main.EvalAborted, match="GEMINI_API_KEY"),
    ):
        rag_eval_main._context_generator(
            IndexKind.PREFIX, empty_key_settings, resources
        )
    assert _opt_in_warning_count(caplog.records) == 0

    caplog.clear()
    keyed_settings = IndexingSettings(
        database_class=DatabaseClass.REAL,
        billing_tier=BillingTier.FREE,
        allow_free_tier_on_real=True,
        gemini_api_key="fake-test-key",
    )
    with (
        caplog.at_level(logging.WARNING, logger="rag_eval"),
        ExitStack() as resources,
    ):
        plain_generator = rag_eval_main._context_generator(
            IndexKind.PLAIN, keyed_settings, resources
        )
    assert isinstance(plain_generator, NoContextGenerator)
    assert _opt_in_warning_count(caplog.records) == 0


@pytest.mark.parametrize(
    (
        "database_class",
        "billing_tier",
        "allow_free_tier_on_real",
        "expected_reason",
        "expected_opted_in",
    ),
    ALL_PRIVACY_COMBINATIONS,
)
def test_rag_eval_rewriter_matrix_and_warning_behavior(
    database_class: DatabaseClass,
    billing_tier: BillingTier,
    allow_free_tier_on_real: bool,
    expected_reason: str | None,
    expected_opted_in: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = QuerySettings(
        database_class=database_class,
        billing_tier=billing_tier,
        allow_free_tier_on_real=allow_free_tier_on_real,
        gemini_api_key="fake-test-key",
    )
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING, logger="rag_eval"),
        ExitStack() as resources,
    ):
        rewriter = rag_eval_main._rewriter(settings, resources)

    if expected_reason is not None:
        assert isinstance(rewriter, RelaxingRewriter)
    else:
        assert isinstance(rewriter, GeminiQueryRewriter)
    assert _opt_in_warning_count(caplog.records) == (1 if expected_opted_in else 0)


def test_rag_eval_rewriter_empty_key_does_not_log_opt_in_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = QuerySettings.from_environment(
        {
            "RAG_DATABASE_CLASS": "real",
            "RAG_LLM_BILLING_TIER": "free",
            "RAG_ALLOW_FREE_TIER_ON_REAL": "true",
            "GEMINI_API_KEY": "",
        }
    )
    with (
        caplog.at_level(logging.WARNING, logger="rag_eval"),
        ExitStack() as resources,
    ):
        rewriter = rag_eval_main._rewriter(settings, resources)

    assert isinstance(rewriter, RelaxingRewriter)
    assert _opt_in_warning_count(caplog.records) == 0


@pytest.mark.parametrize(
    (
        "database_class",
        "billing_tier",
        "allow_free_tier_on_real",
        "expected_reason",
        "expected_opted_in",
    ),
    ALL_PRIVACY_COMBINATIONS,
)
def test_rag_eval_answer_matrix_and_warning_behavior(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    database_class: DatabaseClass,
    billing_tier: BillingTier,
    allow_free_tier_on_real: bool,
    expected_reason: str | None,
    expected_opted_in: bool,
) -> None:
    corpus_path, questions_path, run_dir, _ = _create_eval_answer_fixture(tmp_path)
    monkeypatch.setenv("RAG_DATABASE_CLASS", database_class.value)
    monkeypatch.setenv("RAG_LLM_BILLING_TIER", billing_tier.value)
    monkeypatch.setenv(
        "RAG_ALLOW_FREE_TIER_ON_REAL",
        "true" if allow_free_tier_on_real else "false",
    )
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    monkeypatch.setenv("RAG_EVAL_REQUESTS_PER_MINUTE", "6000")

    client_created = {"called": False}

    def fake_create_http_client(user_agent: str) -> httpx.Client:
        client_created["called"] = True
        return _make_fake_gemini_http_client()

    monkeypatch.setattr(rag_eval_main, "create_http_client", fake_create_http_client)
    arguments = argparse.Namespace(
        corpus=str(corpus_path),
        questions=str(questions_path),
        run=str(run_dir),
    )

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="rag_eval"):
        if expected_reason is not None:
            with pytest.raises(rag_eval_main.EvalAborted, match=expected_reason):
                rag_eval_main._answer(arguments)
            assert client_created["called"] is False
        else:
            exit_code = rag_eval_main._answer(arguments)
            assert exit_code == rag_eval_main.EXIT_OK
            assert client_created["called"] is True
            assert (run_dir / "answers.jsonl").exists()

    assert _opt_in_warning_count(caplog.records) == (1 if expected_opted_in else 0)


@pytest.mark.parametrize("raw_key", ["", "   \t  "])
def test_rag_eval_answer_empty_key_does_not_log_opt_in_warning_or_mutate_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    raw_key: str,
) -> None:
    corpus_path, questions_path, run_dir, manifest_path = _create_eval_answer_fixture(
        tmp_path
    )
    original_manifest = manifest_path.read_text(encoding="utf-8")
    monkeypatch.setenv("RAG_DATABASE_CLASS", "real")
    monkeypatch.setenv("RAG_LLM_BILLING_TIER", "free")
    monkeypatch.setenv("RAG_ALLOW_FREE_TIER_ON_REAL", "true")
    monkeypatch.setenv("GEMINI_API_KEY", raw_key)

    client_created = {"called": False}

    def fail_if_called(user_agent: str) -> httpx.Client:
        client_created["called"] = True
        return _make_fake_gemini_http_client()

    monkeypatch.setattr(rag_eval_main, "create_http_client", fail_if_called)

    arguments = argparse.Namespace(
        corpus=str(corpus_path),
        questions=str(questions_path),
        run=str(run_dir),
    )

    with (
        caplog.at_level(logging.WARNING, logger="rag_eval"),
        pytest.raises(rag_eval_main.EvalAborted, match="GEMINI_API_KEY"),
    ):
        rag_eval_main._answer(arguments)

    assert client_created["called"] is False
    assert _opt_in_warning_count(caplog.records) == 0
    assert manifest_path.read_text(encoding="utf-8") == original_manifest


def test_whitespace_only_direct_api_key_does_not_log_opt_in_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    query_settings = QuerySettings(
        database_class=DatabaseClass.REAL,
        billing_tier=BillingTier.FREE,
        allow_free_tier_on_real=True,
        gemini_api_key="   ",
    )
    indexing_settings = IndexingSettings(
        database_class=DatabaseClass.REAL,
        billing_tier=BillingTier.FREE,
        allow_free_tier_on_real=True,
        gemini_api_key="   ",
    )
    with (
        caplog.at_level(logging.WARNING),
        ExitStack() as resources,
    ):
        assert isinstance(
            worker_main._rewriter(query_settings, resources), RelaxingRewriter
        )
        assert isinstance(
            rag_indexing_main._context_generator(indexing_settings, resources),
            NoContextGenerator,
        )
        assert isinstance(
            rag_eval_main._rewriter(query_settings, resources), RelaxingRewriter
        )
        with pytest.raises(rag_eval_main.EvalAborted, match="GEMINI_API_KEY"):
            rag_eval_main._context_generator(
                IndexKind.PREFIX, indexing_settings, resources
            )

    assert _opt_in_warning_count(caplog.records) == 0


def test_rag_eval_answer_invalid_flag_aborts_cli_without_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    corpus_path, questions_path, run_dir, _ = _create_eval_answer_fixture(tmp_path)
    monkeypatch.setenv("RAG_DATABASE_CLASS", "real")
    monkeypatch.setenv("RAG_LLM_BILLING_TIER", "free")
    monkeypatch.setenv("RAG_ALLOW_FREE_TIER_ON_REAL", "yes")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")

    with caplog.at_level(logging.WARNING, logger="rag_eval"):
        exit_code = rag_eval_main.main(
            [
                "answer",
                "--corpus",
                str(corpus_path),
                "--questions",
                str(questions_path),
                "--run",
                str(run_dir),
            ]
        )

    assert exit_code == rag_eval_main.EXIT_ABORTED
    assert _opt_in_warning_count(caplog.records) == 0
