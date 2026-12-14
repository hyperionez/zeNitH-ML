import argparse
import json
import logging
import re
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
import uvicorn

from ml_worker import __main__ as worker_cli
from ml_worker.config import (
    ConfigurationError,
    IndexingSettings,
    QuerySettings,
    WorkerSettings,
)
from ml_worker.rag import __main__ as indexer_cli
from ml_worker.rag.context_prefix import GeminiContextGenerator, NoContextGenerator
from ml_worker.rag.gemini import GeminiError
from ml_worker.rag.privacy import (
    FREE_TIER_ON_REAL_DATABASE,
    FREE_TIER_ON_REAL_OPT_IN_WARNING,
    BillingTier,
    DatabaseClass,
    free_tier_on_real_opted_in,
    llm_privacy_block_reason,
)
from ml_worker.rag.rewrite import GeminiQueryRewriter, RelaxingRewriter
from ml_worker.rag.store import PostgresIndexStore
from rag_eval import __main__ as eval_cli
from rag_eval.dataset import load_dataset
from rag_eval.variants import IndexKind

CANARY_API_KEY = "AIzaSyCANARY_OPT_IN_SECRET_KEY_90421"
CANARY_DB_PASSWORD = "CANARY_OPT_IN_DB_PASSWORD_77812"
CANARY_DB_URL = f"postgresql://ledger_ml:{CANARY_DB_PASSWORD}@127.0.0.1:5432/ledger"
BACKEND_INFRA_DIR = Path(__file__).resolve().parents[2] / "portofolio-be" / "infra"

INVALID_BOOLEAN_VALUES = [
    "TRUE",
    "True",
    "tRuE",
    "TRUE ",
    " true",
    "true ",
    " true ",
    "\ttrue",
    "true\n",
    "true\r\n",
    "true\x00",
    "FALSE",
    "False",
    "false ",
    " false",
    " ",
    "   ",
    "\t",
    "\n",
    "\u00a0",
    "1",
    "0",
    "on",
    "off",
    "ON",
    "OFF",
    "yes",
    "no",
    "YES",
    "NO",
    "y",
    "n",
    "t",
    "f",
    "tru\u0435",
    "\uff54\uff52\uff55\uff45",
]

NON_BOOLEAN_RUNTIME_VALUES: list[object] = [
    "false",
    "0",
    "no",
    " ",
    "true",
    1,
    0,
    "",
    ["false"],
]


def assert_no_secrets_in_records(
    records: list[logging.LogRecord],
    secrets: tuple[str, ...] = (CANARY_API_KEY, CANARY_DB_PASSWORD),
) -> None:
    for record in records:
        rendered = record.getMessage()
        raw_message = str(record.msg)
        raw_args = str(record.args)
        for secret in secrets:
            assert secret not in rendered
            assert secret not in raw_message
            assert secret not in raw_args


def write_minimal_eval_fixture(root: Path) -> tuple[Path, Path, Path]:
    corpus_path = root / "corpus.jsonl"
    questions_path = root / "questions.jsonl"
    run_folder = root / "run-output"
    run_folder.mkdir(parents=True, exist_ok=True)
    corpus_row = {
        "source_path": "thesis/btc.md",
        "title": "Synthetic BTC Thesis",
        "doc_type": "thesis",
        "asset": "BTC",
        "written_at": "2026-03-01",
        "body": "Synthetic thesis text for opt-in security testing.",
        "sources": ["https://example.invalid/btc"],
    }
    question_row = {
        "id": "q-opt-in-1",
        "question": "What is the synthetic BTC thesis?",
        "as_of": "2026-04-01T00:00:00+07:00",
        "doc_types": ["thesis"],
        "asset": "BTC",
        "category": "single_fact",
        "evidence": [
            {
                "source_path": "thesis/btc.md",
                "quote": "Synthetic thesis text for opt-in security testing.",
            }
        ],
        "reference_answer": "Synthetic thesis text.",
    }
    retrieval_row = {
        "question_id": "q-opt-in-1",
        "variant": "A",
        "status": "ok",
        "ranked": [
            {
                "title": "Synthetic BTC Thesis",
                "written_at": "2026-03-01T00:00:00+07:00",
                "doc_type": "thesis",
                "section": "",
                "content": "Synthetic thesis text for opt-in security testing.",
            }
        ],
    }
    manifest_row = {"run_id": "run-output", "variants": ["A"]}
    corpus_path.write_text(json.dumps(corpus_row) + "\n", encoding="utf-8")
    questions_path.write_text(json.dumps(question_row) + "\n", encoding="utf-8")
    (run_folder / "retrieval.jsonl").write_text(
        json.dumps(retrieval_row) + "\n", encoding="utf-8"
    )
    (run_folder / "manifest.json").write_text(
        json.dumps(manifest_row, indent=2) + "\n", encoding="utf-8"
    )
    return corpus_path, questions_path, run_folder


def extract_compose_service_block(compose_text: str, service_name: str) -> str:
    lines = compose_text.splitlines()
    start_index: int | None = None
    for index, line in enumerate(lines):
        if line == f"  {service_name}:":
            start_index = index
            break
    assert start_index is not None, f"service {service_name} not found in compose.yaml"
    collected = [lines[start_index]]
    for line in lines[start_index + 1 :]:
        if line and not line.startswith(" "):
            break
        if line.startswith("  ") and not line.startswith("    "):
            break
        collected.append(line)
    return "\n".join(collected)


def parse_env_file(text: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or "=" not in line:
            continue
        key, value = line.split("=", 1)
        parsed[key] = value
    return parsed


def resolve_compose_environment(
    service_block: str, env_values: dict[str, str]
) -> dict[str, str]:
    resolved: dict[str, str] = {}
    in_environment = False
    interpolation = re.compile(r"\$\{([A-Za-z0-9_]+):-([^}]*)\}")
    for line in service_block.splitlines():
        if line == "    environment:":
            in_environment = True
            continue
        if in_environment:
            if not line.startswith("      "):
                break
            entry = line.strip()
            key, raw_value = entry.split(":", 1)
            raw_value = raw_value.strip().strip('"')

            def replace_variable(match: re.Match[str]) -> str:
                variable_name = match.group(1)
                default_value = match.group(2)
                actual = env_values.get(variable_name, "")
                return actual if actual != "" else default_value

            resolved[key] = interpolation.sub(replace_variable, raw_value)
    return resolved


class TestStrictBooleanParsing:
    @pytest.mark.parametrize("bad_value", INVALID_BOOLEAN_VALUES)
    def test_lookalike_and_truthy_values_fail_startup_for_both_settings(
        self, bad_value: str
    ) -> None:
        environment = {
            "RAG_DATABASE_CLASS": "real",
            "RAG_LLM_BILLING_TIER": "free",
            "RAG_ALLOW_FREE_TIER_ON_REAL": bad_value,
            "GEMINI_API_KEY": CANARY_API_KEY,
        }
        with pytest.raises(
            ConfigurationError,
            match=r"^RAG_ALLOW_FREE_TIER_ON_REAL must be true or false$",
        ):
            IndexingSettings.from_environment(environment)
        with pytest.raises(
            ConfigurationError,
            match=r"^RAG_ALLOW_FREE_TIER_ON_REAL must be true or false$",
        ):
            QuerySettings.from_environment(environment)

    def test_invalid_flag_error_never_echoes_secret_value(self) -> None:
        environment = {"RAG_ALLOW_FREE_TIER_ON_REAL": CANARY_API_KEY}
        for loader in (
            IndexingSettings.from_environment,
            QuerySettings.from_environment,
        ):
            with pytest.raises(ConfigurationError) as error_info:
                loader(environment)
            assert CANARY_API_KEY not in str(error_info.value)
            assert CANARY_API_KEY not in repr(error_info.value)

    @pytest.mark.parametrize(
        ("environment", "expected"),
        [
            ({}, False),
            ({"RAG_ALLOW_FREE_TIER_ON_REAL": ""}, False),
            ({"RAG_ALLOW_FREE_TIER_ON_REAL": "false"}, False),
            ({"RAG_ALLOW_FREE_TIER_ON_REAL": "true"}, True),
        ],
    )
    def test_absent_empty_and_false_stay_off_and_only_exact_true_enables(
        self, environment: dict[str, str], expected: bool
    ) -> None:
        indexing = IndexingSettings.from_environment(environment)
        query = QuerySettings.from_environment(environment)
        assert indexing.allow_free_tier_on_real is expected
        assert query.allow_free_tier_on_real is expected

    def test_cli_entrypoints_abort_startup_on_invalid_flag_without_http_client(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        def forbid_http_client(_user_agent: str) -> httpx.Client:
            raise AssertionError("HTTP client must not be created when flag is invalid")

        monkeypatch.setattr(worker_cli, "create_http_client", forbid_http_client)
        monkeypatch.setattr(indexer_cli, "create_http_client", forbid_http_client)
        monkeypatch.setattr(eval_cli, "create_http_client", forbid_http_client)
        monkeypatch.setattr(
            uvicorn,
            "run",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("uvicorn must not start")
            ),
        )
        monkeypatch.setattr(
            PostgresIndexStore,
            "connect",
            staticmethod(
                lambda _url: (_ for _ in ()).throw(
                    AssertionError("database must not be opened")
                )
            ),
        )

        monkeypatch.setenv("RAG_ALLOW_FREE_TIER_ON_REAL", "TRUE ")
        monkeypatch.setenv("GEMINI_API_KEY", CANARY_API_KEY)
        with pytest.raises(ConfigurationError):
            worker_cli.main()

        monkeypatch.setenv("RAG_ALLOW_FREE_TIER_ON_REAL", "1")
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            exit_code = indexer_cli.main([])
        assert exit_code == indexer_cli.EXIT_ABORTED
        assert_no_secrets_in_records(caplog.records)

        corpus_path, questions_path, run_folder = write_minimal_eval_fixture(tmp_path)
        monkeypatch.setenv("RAG_ALLOW_FREE_TIER_ON_REAL", "on")
        monkeypatch.setenv("RAG_EVAL_PREFIX_URL", CANARY_DB_URL)
        monkeypatch.setenv("RAG_EVAL_PLAIN_URL", CANARY_DB_URL)
        for command_args in (
            [
                "index",
                "--corpus",
                str(corpus_path),
                "--questions",
                str(questions_path),
            ],
            [
                "run",
                "--corpus",
                str(corpus_path),
                "--questions",
                str(questions_path),
                "--out",
                str(tmp_path / "new-out"),
            ],
            [
                "answer",
                "--corpus",
                str(corpus_path),
                "--questions",
                str(questions_path),
                "--run",
                str(run_folder),
            ],
        ):
            caplog.clear()
            with caplog.at_level(logging.WARNING):
                eval_exit = eval_cli.main(command_args)
            assert eval_exit == eval_cli.EXIT_ABORTED
            assert_no_secrets_in_records(caplog.records)


class TestPrivacyGuardDefenseInDepth:
    @pytest.mark.parametrize(
        ("database_class", "billing_tier"),
        [
            (DatabaseClass.DEMO, BillingTier.FREE),
            (DatabaseClass.DEMO, BillingTier.PAID),
            (DatabaseClass.REAL, BillingTier.PAID),
        ],
    )
    @pytest.mark.parametrize("allow_flag", [False, True])
    def test_demo_and_paid_combinations_are_unchanged_regardless_of_flag(
        self,
        database_class: DatabaseClass,
        billing_tier: BillingTier,
        allow_flag: bool,
    ) -> None:
        assert llm_privacy_block_reason(database_class, billing_tier) is None
        assert (
            llm_privacy_block_reason(
                database_class,
                billing_tier,
                allow_free_tier_on_real=allow_flag,
            )
            is None
        )
        assert (
            free_tier_on_real_opted_in(
                database_class,
                billing_tier,
                allow_free_tier_on_real=allow_flag,
            )
            is False
        )

    def test_real_free_blocked_by_default_and_flag_is_keyword_only(self) -> None:
        assert (
            llm_privacy_block_reason(DatabaseClass.REAL, BillingTier.FREE)
            == FREE_TIER_ON_REAL_DATABASE
        )
        assert (
            llm_privacy_block_reason(
                DatabaseClass.REAL,
                BillingTier.FREE,
                allow_free_tier_on_real=False,
            )
            == FREE_TIER_ON_REAL_DATABASE
        )
        assert (
            llm_privacy_block_reason(
                DatabaseClass.REAL,
                BillingTier.FREE,
                allow_free_tier_on_real=True,
            )
            is None
        )
        assert (
            free_tier_on_real_opted_in(
                DatabaseClass.REAL,
                BillingTier.FREE,
                allow_free_tier_on_real=False,
            )
            is False
        )
        assert (
            free_tier_on_real_opted_in(
                DatabaseClass.REAL,
                BillingTier.FREE,
                allow_free_tier_on_real=True,
            )
            is True
        )
        with pytest.raises(TypeError):
            cast(Any, llm_privacy_block_reason)(
                DatabaseClass.REAL, BillingTier.FREE, True
            )

    @pytest.mark.parametrize("bad_value", NON_BOOLEAN_RUNTIME_VALUES)
    def test_non_boolean_flag_values_cannot_unblock_real_free_tier(
        self, bad_value: object
    ) -> None:
        with pytest.raises((TypeError, ValueError)):
            llm_privacy_block_reason(
                DatabaseClass.REAL,
                BillingTier.FREE,
                allow_free_tier_on_real=cast(Any, bad_value),
            )
        with pytest.raises((TypeError, ValueError)):
            free_tier_on_real_opted_in(
                DatabaseClass.REAL,
                BillingTier.FREE,
                allow_free_tier_on_real=cast(Any, bad_value),
            )
        with pytest.raises(ConfigurationError):
            IndexingSettings(allow_free_tier_on_real=cast(Any, bad_value))
        with pytest.raises(ConfigurationError):
            QuerySettings(allow_free_tier_on_real=cast(Any, bad_value))

    def test_raw_strings_cannot_bypass_opt_in_warning_detection(self) -> None:
        with pytest.raises((TypeError, ValueError)):
            llm_privacy_block_reason(
                cast(Any, "real"),
                cast(Any, "free"),
                allow_free_tier_on_real=True,
            )
        with pytest.raises((TypeError, ValueError)):
            free_tier_on_real_opted_in(
                cast(Any, "real"),
                cast(Any, "free"),
                allow_free_tier_on_real=True,
            )


class TestCallersWarningAndSecretHygiene:
    def test_all_callers_block_real_free_when_flag_false_without_creating_http_client(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        def forbid_http_client(_user_agent: str) -> httpx.Client:
            raise AssertionError("HTTP client must not be created when blocked")

        monkeypatch.setattr(worker_cli, "create_http_client", forbid_http_client)
        monkeypatch.setattr(indexer_cli, "create_http_client", forbid_http_client)
        monkeypatch.setattr(eval_cli, "create_http_client", forbid_http_client)

        query_settings = QuerySettings(
            database_url=CANARY_DB_URL,
            gemini_api_key=CANARY_API_KEY,
            database_class=DatabaseClass.REAL,
            billing_tier=BillingTier.FREE,
            allow_free_tier_on_real=False,
        )
        indexing_settings = IndexingSettings(
            database_url=CANARY_DB_URL,
            gemini_api_key=CANARY_API_KEY,
            database_class=DatabaseClass.REAL,
            billing_tier=BillingTier.FREE,
            allow_free_tier_on_real=False,
        )

        with caplog.at_level(logging.WARNING), ExitStack() as resources:
            assert isinstance(
                worker_cli._rewriter(query_settings, resources), RelaxingRewriter
            )
            assert isinstance(
                indexer_cli._context_generator(indexing_settings, resources),
                NoContextGenerator,
            )
            assert isinstance(
                eval_cli._rewriter(query_settings, resources), RelaxingRewriter
            )
            with pytest.raises(eval_cli.EvalAborted) as index_error:
                eval_cli._context_generator(
                    IndexKind.PREFIX, indexing_settings, resources
                )
            assert CANARY_API_KEY not in str(index_error.value)

        corpus_path, questions_path, run_folder = write_minimal_eval_fixture(tmp_path)
        monkeypatch.setenv("RAG_DATABASE_CLASS", "real")
        monkeypatch.setenv("RAG_LLM_BILLING_TIER", "free")
        monkeypatch.setenv("RAG_ALLOW_FREE_TIER_ON_REAL", "false")
        monkeypatch.setenv("GEMINI_API_KEY", CANARY_API_KEY)
        monkeypatch.setenv("ML_DATABASE_URL", CANARY_DB_URL)
        monkeypatch.setenv("RAG_EVAL_PREFIX_URL", CANARY_DB_URL)
        monkeypatch.setenv("RAG_EVAL_PLAIN_URL", CANARY_DB_URL)
        arguments = argparse.Namespace(
            corpus=str(corpus_path),
            questions=str(questions_path),
            run=str(run_folder),
        )
        with (
            caplog.at_level(logging.WARNING),
            pytest.raises(eval_cli.EvalAborted) as answer_error,
        ):
            eval_cli._answer(arguments)
        assert CANARY_API_KEY not in str(answer_error.value)
        assert all(
            FREE_TIER_ON_REAL_OPT_IN_WARNING not in record.getMessage()
            for record in caplog.records
        )
        assert_no_secrets_in_records(caplog.records)

    def test_all_callers_emit_warning_once_and_never_log_api_key_when_opted_in(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        def stub_transport(request: httpx.Request) -> httpx.Response:
            body_text = json.dumps(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": json.dumps(
                                            {
                                                "correct": True,
                                                "grounded": True,
                                                "reason": "Synthetic ok.",
                                            }
                                        )
                                    }
                                ]
                            }
                        }
                    ]
                }
            )
            return httpx.Response(200, text=body_text)

        def make_mock_client(_user_agent: str) -> httpx.Client:
            return httpx.Client(transport=httpx.MockTransport(stub_transport))

        monkeypatch.setattr(worker_cli, "create_http_client", make_mock_client)
        monkeypatch.setattr(indexer_cli, "create_http_client", make_mock_client)
        monkeypatch.setattr(eval_cli, "create_http_client", make_mock_client)

        query_settings = QuerySettings(
            database_url=CANARY_DB_URL,
            gemini_api_key=CANARY_API_KEY,
            database_class=DatabaseClass.REAL,
            billing_tier=BillingTier.FREE,
            allow_free_tier_on_real=True,
        )
        indexing_settings = IndexingSettings(
            database_url=CANARY_DB_URL,
            gemini_api_key=CANARY_API_KEY,
            database_class=DatabaseClass.REAL,
            billing_tier=BillingTier.FREE,
            allow_free_tier_on_real=True,
        )
        assert CANARY_API_KEY not in repr(query_settings)
        assert CANARY_DB_PASSWORD not in repr(query_settings)
        assert CANARY_API_KEY not in repr(indexing_settings)
        assert CANARY_DB_PASSWORD not in repr(indexing_settings)

        callers: tuple[tuple[str, Callable[[ExitStack], bool]], ...] = (
            (
                "worker_rewriter",
                lambda resources: isinstance(
                    worker_cli._rewriter(query_settings, resources),
                    GeminiQueryRewriter,
                ),
            ),
            (
                "indexer_context",
                lambda resources: isinstance(
                    indexer_cli._context_generator(indexing_settings, resources),
                    GeminiContextGenerator,
                ),
            ),
            (
                "eval_context",
                lambda resources: isinstance(
                    eval_cli._context_generator(
                        IndexKind.PREFIX, indexing_settings, resources
                    ),
                    GeminiContextGenerator,
                ),
            ),
            (
                "eval_rewriter",
                lambda resources: isinstance(
                    eval_cli._rewriter(query_settings, resources),
                    GeminiQueryRewriter,
                ),
            ),
        )
        for label, invoke in callers:
            caplog.clear()
            with caplog.at_level(logging.WARNING), ExitStack() as resources:
                assert invoke(resources) is True, label
            opt_in_warnings = [
                record
                for record in caplog.records
                if record.levelno == logging.WARNING
                and FREE_TIER_ON_REAL_OPT_IN_WARNING in record.getMessage()
            ]
            assert len(opt_in_warnings) == 1, label
            assert_no_secrets_in_records(caplog.records)

        corpus_path, questions_path, run_folder = write_minimal_eval_fixture(tmp_path)
        monkeypatch.setenv("RAG_DATABASE_CLASS", "real")
        monkeypatch.setenv("RAG_LLM_BILLING_TIER", "free")
        monkeypatch.setenv("RAG_ALLOW_FREE_TIER_ON_REAL", "true")
        monkeypatch.setenv("GEMINI_API_KEY", CANARY_API_KEY)
        monkeypatch.setenv("ML_DATABASE_URL", CANARY_DB_URL)
        monkeypatch.setenv("RAG_EVAL_PREFIX_URL", CANARY_DB_URL)
        monkeypatch.setenv("RAG_EVAL_PLAIN_URL", CANARY_DB_URL)
        monkeypatch.setenv("RAG_EVAL_REQUESTS_PER_MINUTE", "60000")
        arguments = argparse.Namespace(
            corpus=str(corpus_path),
            questions=str(questions_path),
            run=str(run_folder),
        )
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            result = eval_cli._answer(arguments)
        assert result == eval_cli.EXIT_OK
        opt_in_warnings = [
            record
            for record in caplog.records
            if record.levelno == logging.WARNING
            and FREE_TIER_ON_REAL_OPT_IN_WARNING in record.getMessage()
        ]
        assert len(opt_in_warnings) == 1
        assert_no_secrets_in_records(caplog.records)

        manifest = eval_cli._manifest(
            argparse.Namespace(
                corpus=str(corpus_path),
                questions=str(questions_path),
                out=str(run_folder),
            ),
            load_dataset(corpus_path, questions_path),
            eval_cli._variants("A"),
            query_settings,
            WorkerSettings(),
        )
        manifest_text = json.dumps(manifest)
        assert CANARY_API_KEY not in manifest_text
        assert CANARY_DB_PASSWORD not in manifest_text

    @pytest.mark.parametrize("empty_key", ["", "   "])
    def test_all_callers_suppress_warning_and_never_start_gemini_when_api_key_empty(
        self,
        empty_key: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        def forbid_http_client(_user_agent: str) -> httpx.Client:
            raise AssertionError("HTTP client must not be created without API key")

        monkeypatch.setattr(worker_cli, "create_http_client", forbid_http_client)
        monkeypatch.setattr(indexer_cli, "create_http_client", forbid_http_client)
        monkeypatch.setattr(eval_cli, "create_http_client", forbid_http_client)

        query_settings = QuerySettings.from_environment(
            {
                "RAG_DATABASE_CLASS": "real",
                "RAG_LLM_BILLING_TIER": "free",
                "RAG_ALLOW_FREE_TIER_ON_REAL": "true",
                "GEMINI_API_KEY": empty_key,
            }
        )
        indexing_settings = IndexingSettings.from_environment(
            {
                "RAG_DATABASE_CLASS": "real",
                "RAG_LLM_BILLING_TIER": "free",
                "RAG_ALLOW_FREE_TIER_ON_REAL": "true",
                "GEMINI_API_KEY": empty_key,
            }
        )

        caplog.clear()
        with caplog.at_level(logging.WARNING), ExitStack() as resources:
            assert isinstance(
                worker_cli._rewriter(query_settings, resources), RelaxingRewriter
            )
            assert isinstance(
                indexer_cli._context_generator(indexing_settings, resources),
                NoContextGenerator,
            )
            assert isinstance(
                eval_cli._rewriter(query_settings, resources), RelaxingRewriter
            )
            with pytest.raises(eval_cli.EvalAborted):
                eval_cli._context_generator(
                    IndexKind.PREFIX, indexing_settings, resources
                )
        assert all(
            FREE_TIER_ON_REAL_OPT_IN_WARNING not in record.getMessage()
            for record in caplog.records
        )

        corpus_path, questions_path, run_folder = write_minimal_eval_fixture(tmp_path)
        manifest_path = run_folder / "manifest.json"
        original_manifest = manifest_path.read_text(encoding="utf-8")
        monkeypatch.setenv("RAG_DATABASE_CLASS", "real")
        monkeypatch.setenv("RAG_LLM_BILLING_TIER", "free")
        monkeypatch.setenv("RAG_ALLOW_FREE_TIER_ON_REAL", "true")
        monkeypatch.setenv("GEMINI_API_KEY", empty_key)
        monkeypatch.setenv("RAG_EVAL_PREFIX_URL", CANARY_DB_URL)
        monkeypatch.setenv("RAG_EVAL_PLAIN_URL", CANARY_DB_URL)
        arguments = argparse.Namespace(
            corpus=str(corpus_path),
            questions=str(questions_path),
            run=str(run_folder),
        )
        caplog.clear()
        with (
            caplog.at_level(logging.WARNING),
            pytest.raises((eval_cli.EvalAborted, GeminiError)),
        ):
            eval_cli._answer(arguments)
        assert all(
            FREE_TIER_ON_REAL_OPT_IN_WARNING not in record.getMessage()
            for record in caplog.records
        )
        assert manifest_path.read_text(encoding="utf-8") == original_manifest

    @pytest.mark.parametrize(
        ("database_class", "billing_tier"),
        [
            (DatabaseClass.DEMO, BillingTier.FREE),
            (DatabaseClass.DEMO, BillingTier.PAID),
            (DatabaseClass.REAL, BillingTier.PAID),
        ],
    )
    @pytest.mark.parametrize("allow_flag", [False, True])
    def test_demo_and_paid_callers_unchanged_and_never_emit_opt_in_warning_or_leak_key(
        self,
        database_class: DatabaseClass,
        billing_tier: BillingTier,
        allow_flag: bool,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        def make_mock_client(_user_agent: str) -> httpx.Client:
            return httpx.Client(
                transport=httpx.MockTransport(
                    lambda _request: httpx.Response(200, json={"candidates": []})
                )
            )

        monkeypatch.setattr(worker_cli, "create_http_client", make_mock_client)
        monkeypatch.setattr(indexer_cli, "create_http_client", make_mock_client)
        monkeypatch.setattr(eval_cli, "create_http_client", make_mock_client)

        query_settings = QuerySettings(
            database_url=CANARY_DB_URL,
            gemini_api_key=CANARY_API_KEY,
            database_class=database_class,
            billing_tier=billing_tier,
            allow_free_tier_on_real=allow_flag,
        )
        indexing_settings = IndexingSettings(
            database_url=CANARY_DB_URL,
            gemini_api_key=CANARY_API_KEY,
            database_class=database_class,
            billing_tier=billing_tier,
            allow_free_tier_on_real=allow_flag,
        )

        caplog.clear()
        with caplog.at_level(logging.WARNING), ExitStack() as resources:
            assert isinstance(
                worker_cli._rewriter(query_settings, resources), GeminiQueryRewriter
            )
            assert isinstance(
                indexer_cli._context_generator(indexing_settings, resources),
                GeminiContextGenerator,
            )
            assert isinstance(
                eval_cli._context_generator(
                    IndexKind.PREFIX, indexing_settings, resources
                ),
                GeminiContextGenerator,
            )
            assert isinstance(
                eval_cli._rewriter(query_settings, resources), GeminiQueryRewriter
            )
        assert all(
            FREE_TIER_ON_REAL_OPT_IN_WARNING not in record.getMessage()
            for record in caplog.records
        )
        assert_no_secrets_in_records(caplog.records)


class TestComposeAndEnvExampleDefaults:
    def test_compose_and_env_example_default_opt_in_to_false_and_fail_closed(
        self,
    ) -> None:
        compose_path = BACKEND_INFRA_DIR / "compose.yaml"
        env_example_path = BACKEND_INFRA_DIR / ".env.example"
        if not compose_path.is_file() or not env_example_path.is_file():
            pytest.skip("sibling portofolio-be infra directory not present")

        compose_text = compose_path.read_text(encoding="utf-8")
        env_example_text = env_example_path.read_text(encoding="utf-8")
        worker_block = extract_compose_service_block(compose_text, "ml-worker")

        assert (
            "RAG_ALLOW_FREE_TIER_ON_REAL: ${RAG_ALLOW_FREE_TIER_ON_REAL:-false}"
            in worker_block
        )
        assert "RAG_LLM_BILLING_TIER: ${RAG_LLM_BILLING_TIER:-free}" in worker_block
        assert "RAG_DATABASE_CLASS: ${RAG_DATABASE_CLASS:-real}" in worker_block
        assert "GEMINI_API_KEY: ${ML_GEMINI_API_KEY:-}" in worker_block

        example_values = parse_env_file(env_example_text)
        assert example_values.get("RAG_ALLOW_FREE_TIER_ON_REAL") == "false"
        assert example_values.get("RAG_LLM_BILLING_TIER") == "free"
        assert example_values.get("RAG_DATABASE_CLASS") == "real"
        assert example_values.get("ML_GEMINI_API_KEY") == ""

        for env_source in (example_values, {}):
            resolved_env = resolve_compose_environment(worker_block, env_source)
            assert resolved_env["RAG_ALLOW_FREE_TIER_ON_REAL"] == "false"
            assert resolved_env["RAG_LLM_BILLING_TIER"] == "free"
            assert resolved_env["RAG_DATABASE_CLASS"] == "real"
            indexing = IndexingSettings.from_environment(resolved_env)
            query = QuerySettings.from_environment(resolved_env)
            assert indexing.allow_free_tier_on_real is False
            assert query.allow_free_tier_on_real is False
            assert (
                llm_privacy_block_reason(
                    indexing.database_class,
                    indexing.billing_tier,
                    allow_free_tier_on_real=indexing.allow_free_tier_on_real,
                )
                == FREE_TIER_ON_REAL_DATABASE
            )
            assert (
                llm_privacy_block_reason(
                    query.database_class,
                    query.billing_tier,
                    allow_free_tier_on_real=query.allow_free_tier_on_real,
                )
                == FREE_TIER_ON_REAL_DATABASE
            )
