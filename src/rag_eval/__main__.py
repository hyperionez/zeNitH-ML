import argparse
import dataclasses
import hashlib
import json
import logging
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

import httpx

from ml_worker.config import (
    ConfigurationError,
    IndexingSettings,
    QuerySettings,
    WorkerSettings,
)
from ml_worker.embedding import Embedder, EmbeddingError, SentenceTransformerEmbedder
from ml_worker.rag.chunking import MarkdownChunker
from ml_worker.rag.context_prefix import (
    ContextGenerator,
    GeminiContextGenerator,
    NoContextGenerator,
)
from ml_worker.rag.gemini import GeminiClient, GeminiError, create_http_client
from ml_worker.rag.indexer import IndexingAborted, Indexer, pipeline_signature
from ml_worker.rag.privacy import (
    FREE_TIER_ON_REAL_OPT_IN_WARNING,
    free_tier_on_real_opted_in,
    llm_privacy_block_reason,
)
from ml_worker.rag.reranker import CrossEncoderReranker, RerankError
from ml_worker.rag.retrieval import SearchStoreError, connect
from ml_worker.rag.rewrite import GeminiQueryRewriter, QueryRewriter, RelaxingRewriter
from ml_worker.rag.store import IndexStoreError, PostgresIndexStore
from rag_eval.answers import (
    ANSWER_PROMPT_VERSION,
    JUDGE_PROMPT_VERSION,
    AnswerJudge,
    AnswerMode,
    Passage,
)
from rag_eval.dataset import Dataset, DatasetError, load_dataset, write_corpus
from rag_eval.report import ReportError, evaluate, read_json_object, read_jsonl
from rag_eval.runner import RetrievalRunner, missing_labels
from rag_eval.settings import EvalSettings
from rag_eval.variants import (
    VARIANTS,
    VARIANTS_BY_KEY,
    EvalSearchStore,
    IndexKind,
    Variant,
)

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_ABORTED = 2
USER_AGENT = "zenith-rag-eval"
MANIFEST = "manifest.json"
RETRIEVAL = "retrieval.jsonl"
ANSWERS = "answers.jsonl"
SUMMARY = "summary.json"
REPORT = "report.md"

logger = logging.getLogger("rag_eval")


class EvalAborted(RuntimeError):
    pass


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parse_arguments(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stderr
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    command: Callable[[argparse.Namespace], int] = arguments.command
    try:
        return command(arguments)
    except (DatasetError, ReportError, ConfigurationError, EvalAborted) as error:
        logger.error("%s", error)
        return EXIT_ABORTED
    except (
        IndexStoreError,
        SearchStoreError,
        EmbeddingError,
        RerankError,
        IndexingAborted,
    ) as error:
        logger.error("evaluation stopped: %s", error)
        return EXIT_ABORTED
    except GeminiError as error:
        logger.error("evaluation stopped: Gemini %s", error.kind.value)
        return EXIT_ABORTED


def _check(arguments: argparse.Namespace) -> int:
    dataset = _dataset(arguments)
    doc_types = Counter(document.doc_type for document in dataset.documents)
    categories = Counter(question.category.value for question in dataset.questions)
    print(f"documents: {len(dataset.documents)}")
    for name, count in sorted(doc_types.items()):
        print(f"  {name}: {count}")
    print(f"questions: {len(dataset.questions)}")
    for name, count in sorted(categories.items()):
        print(f"  {name}: {count}")
    return EXIT_OK


def _index(arguments: argparse.Namespace) -> int:
    dataset = _dataset(arguments)
    eval_settings = EvalSettings.from_environment()
    worker_settings = WorkerSettings.from_environment()
    indexing = IndexingSettings.from_environment()
    targets = (
        list(IndexKind) if arguments.index == "both" else [IndexKind(arguments.index)]
    )
    embedder: Embedder | None = None

    def embedder_factory() -> Embedder:
        nonlocal embedder
        if embedder is None:
            embedder = SentenceTransformerEmbedder.from_settings(worker_settings)
        return embedder

    failed = False
    with ExitStack() as resources, tempfile.TemporaryDirectory() as folder:
        knowledge = Path(folder)
        write_corpus(dataset.documents, knowledge)
        for target in targets:
            generator = _context_generator(target, indexing, resources)
            chunker = MarkdownChunker(indexing.chunk_characters, indexing.chunk_overlap)
            store = PostgresIndexStore.connect(eval_settings.database_url(target))
            resources.callback(store.close)
            report = Indexer(
                knowledge_dir=knowledge,
                store=store,
                chunker=chunker,
                context_generator=generator,
                embedder_factory=embedder_factory,
                signature=pipeline_signature(
                    chunker.signature,
                    worker_settings.model_name,
                    worker_settings.model_revision,
                    generator.signature,
                ),
                max_document_bytes=indexing.max_document_bytes,
            ).run(allow_empty=True)
            print(
                f"{target.value}: indexed {len(report.indexed)}, unchanged "
                f"{len(report.unchanged)}, removed {len(report.removed)}, failed "
                f"{len(report.failed)}, index version {report.index_version}"
            )
            for source_path, reason in report.failed:
                print(f"  ! {source_path}: {reason}")
            failed = failed or bool(report.failed)
            missing = _missing_labels(dataset, eval_settings, target)
            for label in missing:
                print(f"  label not found in any chunk: {label}")
            failed = failed or bool(missing)
    return EXIT_FAILED if failed else EXIT_OK


def _run(arguments: argparse.Namespace) -> int:
    dataset = _dataset(arguments)
    eval_settings = EvalSettings.from_environment()
    worker_settings = WorkerSettings.from_environment()
    query_settings = QuerySettings.from_environment()
    variants = _variants(arguments.variants)
    output = _new_output(arguments.out)
    for target in {variant.index for variant in variants}:
        missing = _missing_labels(dataset, eval_settings, target)
        if missing:
            raise EvalAborted(
                f"{len(missing)} labels match no chunk in the {target.value} index; "
                "run the index command and fix the labels first"
            )
    with ExitStack() as resources:
        rewriter = _rewriter(query_settings, resources)
        runner = RetrievalRunner(
            settings=query_settings,
            embedder=SentenceTransformerEmbedder.from_settings(worker_settings),
            reranker=CrossEncoderReranker.from_settings(query_settings),
            rewriter=rewriter,
        )
        stores: dict[str, EvalSearchStore] = {}
        versions: dict[str, int] = {}
        for variant in variants:
            connection = resources.enter_context(
                connect(eval_settings.database_url(variant.index))
            )
            stores[variant.key] = EvalSearchStore(connection, variant.retrieval)
            versions[variant.index.value] = stores[variant.key].index_version()
        manifest = _manifest(
            arguments, dataset, variants, query_settings, worker_settings
        )
        manifest["index_versions"] = versions
        manifest["rewrite_mode"] = rewriter.mode.value
        _write_json(output / MANIFEST, manifest)
        with (output / RETRIEVAL).open("w", encoding="utf-8", newline="\n") as handle:
            for number, question in enumerate(dataset.questions, start=1):
                for variant in variants:
                    record = runner.run(variant, question, stores[variant.key])
                    handle.write(
                        json.dumps(record.to_json(), ensure_ascii=False) + "\n"
                    )
                logger.info("question %d of %d done", number, len(dataset.questions))
    print(f"retrieval results: {output / RETRIEVAL}")
    return EXIT_OK


def _answer(arguments: argparse.Namespace) -> int:
    dataset = _dataset(arguments)
    eval_settings = EvalSettings.from_environment()
    indexing = IndexingSettings.from_environment()
    reason = llm_privacy_block_reason(
        indexing.database_class,
        indexing.billing_tier,
        allow_free_tier_on_real=indexing.allow_free_tier_on_real,
    )
    if reason is not None:
        raise EvalAborted(f"answers need an LLM: {reason}")
    if not indexing.gemini_api_key.strip():
        raise EvalAborted("answers need GEMINI_API_KEY")
    run_folder = Path(arguments.run)
    retrieval = [
        record
        for record in read_jsonl(run_folder / RETRIEVAL)
        if record.get("variant") == "A"
    ]
    if not retrieval:
        raise EvalAborted(
            "retrieval results hold no variant A rows; run with variant A"
        )
    by_question = {str(record.get("question_id")): record for record in retrieval}
    target = run_folder / ANSWERS
    manifest_path = run_folder / MANIFEST
    manifest = read_json_object(manifest_path)
    answer_settings = {
        "answer_model": eval_settings.answer_model,
        "judge_model": eval_settings.judge_model,
        "answer_prompt": ANSWER_PROMPT_VERSION,
        "judge_prompt": JUDGE_PROMPT_VERSION,
    }
    done = _answered(target, manifest.get("answers"), answer_settings)
    manifest["answers"] = answer_settings
    _write_json(manifest_path, manifest)
    if free_tier_on_real_opted_in(
        indexing.database_class,
        indexing.billing_tier,
        allow_free_tier_on_real=indexing.allow_free_tier_on_real,
    ):
        logger.warning(FREE_TIER_ON_REAL_OPT_IN_WARNING)
    with ExitStack() as resources:
        client = resources.enter_context(create_http_client(USER_AGENT))
        judge = AnswerJudge(
            answerer=_gemini(
                client, indexing, eval_settings, eval_settings.answer_model
            ),
            judge=_gemini(client, indexing, eval_settings, eval_settings.judge_model),
        )
        with target.open("a", encoding="utf-8", newline="\n") as handle:
            for number, question in enumerate(dataset.questions, start=1):
                record = by_question.get(question.question_id)
                if record is None:
                    raise EvalAborted(f"no variant A result for {question.question_id}")
                if (question.question_id, AnswerMode.RAG.value) not in done:
                    row = judge.rag(
                        question, str(record.get("status")), _passages(record)
                    )
                    handle.write(json.dumps(row.to_json(), ensure_ascii=False) + "\n")
                    handle.flush()
                if (question.question_id, AnswerMode.LONG_CONTEXT.value) not in done:
                    row = judge.long_context(
                        question, dataset.documents, dataset.parsed
                    )
                    handle.write(json.dumps(row.to_json(), ensure_ascii=False) + "\n")
                    handle.flush()
                logger.info(
                    "question %d of %d answered", number, len(dataset.questions)
                )
    print(f"answers: {target}")
    return EXIT_OK


def _report(arguments: argparse.Namespace) -> int:
    dataset = _dataset(arguments)
    run_folder = Path(arguments.run)
    manifest = read_json_object(run_folder / MANIFEST)
    answers_path = run_folder / ANSWERS
    threshold = manifest.get("score_threshold")
    summary, markdown = evaluate(
        manifest,
        read_jsonl(run_folder / RETRIEVAL),
        read_jsonl(answers_path) if answers_path.exists() else None,
        dataset.questions,
        float(threshold) if isinstance(threshold, (int, float)) else 0.3,
    )
    _write_json(run_folder / SUMMARY, summary)
    (run_folder / REPORT).write_text(markdown, encoding="utf-8", newline="\n")
    print(f"report: {run_folder / REPORT}")
    return EXIT_OK


def _dataset(arguments: argparse.Namespace) -> Dataset:
    return load_dataset(Path(arguments.corpus), Path(arguments.questions))


def _variants(raw: str) -> list[Variant]:
    keys = [key for key in raw.upper().replace(",", "") if not key.isspace()]
    unknown = [key for key in keys if key not in VARIANTS_BY_KEY]
    if unknown or not keys:
        raise EvalAborted(f"variants must be letters from {''.join(VARIANTS_BY_KEY)}")
    return [VARIANTS_BY_KEY[key] for key in dict.fromkeys(keys)]


def _new_output(raw: str) -> Path:
    output = Path(raw)
    if output.exists() and any(output.iterdir()):
        raise EvalAborted(f"{output} is not empty; choose a new output folder")
    output.mkdir(parents=True, exist_ok=True)
    return output


def _missing_labels(
    dataset: Dataset, settings: EvalSettings, target: IndexKind
) -> list[str]:
    with connect(settings.database_url(target)) as connection:
        chunks = EvalSearchStore(connection, VARIANTS[0].retrieval).all_chunks()
    return missing_labels(dataset.questions, chunks)


def _context_generator(
    target: IndexKind, settings: IndexingSettings, resources: ExitStack
) -> ContextGenerator:
    if target is IndexKind.PLAIN:
        return NoContextGenerator()
    reason = llm_privacy_block_reason(
        settings.database_class,
        settings.billing_tier,
        allow_free_tier_on_real=settings.allow_free_tier_on_real,
    )
    if reason is not None:
        raise EvalAborted(f"the prefix index needs Gemini: {reason}")
    if not settings.gemini_api_key.strip():
        raise EvalAborted("the prefix index needs GEMINI_API_KEY")
    if free_tier_on_real_opted_in(
        settings.database_class,
        settings.billing_tier,
        allow_free_tier_on_real=settings.allow_free_tier_on_real,
    ):
        logger.warning(FREE_TIER_ON_REAL_OPT_IN_WARNING)
    client = resources.enter_context(create_http_client(USER_AGENT))
    return GeminiContextGenerator.from_settings(settings, client)


def _rewriter(settings: QuerySettings, resources: ExitStack) -> QueryRewriter:
    reason = llm_privacy_block_reason(
        settings.database_class,
        settings.billing_tier,
        allow_free_tier_on_real=settings.allow_free_tier_on_real,
    )
    if reason is not None or not settings.gemini_api_key.strip():
        logger.warning("variant A rewrites by relaxing filters, without Gemini")
        return RelaxingRewriter()
    if free_tier_on_real_opted_in(
        settings.database_class,
        settings.billing_tier,
        allow_free_tier_on_real=settings.allow_free_tier_on_real,
    ):
        logger.warning(FREE_TIER_ON_REAL_OPT_IN_WARNING)
    client = resources.enter_context(create_http_client(USER_AGENT))
    return GeminiQueryRewriter.from_settings(settings, client)


def _gemini(
    client: httpx.Client,
    indexing: IndexingSettings,
    eval_settings: EvalSettings,
    model: str,
) -> GeminiClient:
    return GeminiClient(
        client=client,
        base_url=indexing.gemini_base_url,
        api_key=indexing.gemini_api_key,
        model=model,
        requests_per_minute=eval_settings.answer_requests_per_minute,
        max_retries=indexing.llm_max_retries,
    )


def _answered(
    target: Path, previous: object, answer_settings: Mapping[str, str]
) -> set[tuple[str, str]]:
    if not target.exists():
        return set()
    if previous != answer_settings:
        raise EvalAborted(
            f"{target} was answered with other models or prompts; "
            "remove it to answer again"
        )
    kept = [row for row in read_jsonl(target) if row.get("error") is None]
    temporary = target.with_name(f"{target.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(target)
    return {(str(row.get("question_id")), str(row.get("mode"))) for row in kept}


def _passages(record: dict[str, object]) -> list[Passage]:
    ranked = record.get("ranked")
    if not isinstance(ranked, list):
        raise ReportError("variant A result holds no ranked list")
    passages: list[Passage] = []
    for chunk in ranked:
        if not isinstance(chunk, dict):
            raise ReportError("variant A result holds a chunk that is not an object")
        passages.append(
            Passage(
                title=str(chunk.get("title", "")),
                written_at=str(chunk.get("written_at", ""))[:10],
                doc_type=str(chunk.get("doc_type", "")),
                section=str(chunk.get("section", "")),
                content=str(chunk.get("content", "")),
            )
        )
    return passages


def _manifest(
    arguments: argparse.Namespace,
    dataset: Dataset,
    variants: Sequence[Variant],
    query_settings: QuerySettings,
    worker_settings: WorkerSettings,
) -> dict[str, object]:
    public = {
        key: value
        for key, value in dataclasses.asdict(query_settings).items()
        if key not in {"database_url", "gemini_api_key"}
    }
    return {
        "run_id": Path(arguments.out).name,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "questions": len(dataset.questions),
        "documents": len(dataset.documents),
        "corpus_sha256": _sha256(Path(arguments.corpus)),
        "questions_sha256": _sha256(Path(arguments.questions)),
        "variants": [variant.key for variant in variants],
        "embedding_model": worker_settings.model_name,
        "embedding_revision": worker_settings.model_revision,
        "score_threshold": query_settings.score_threshold,
        "query_settings": {key: str(value) for key, value in public.items()},
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="rag-eval", description="Evaluate RAG retrieval and answers."
    )
    commands = parser.add_subparsers(required=True)

    def add(
        name: str, handler: Callable[[argparse.Namespace], int], text: str
    ) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=text, description=text)
        command.add_argument("--corpus", required=True, help="corpus JSONL file")
        command.add_argument("--questions", required=True, help="questions JSONL file")
        command.set_defaults(command=handler)
        return command

    add("check", _check, "validate the corpus and the questions")
    index = add("index", _index, "index the corpus into the evaluation databases")
    index.add_argument("--index", choices=["prefix", "plain", "both"], default="both")
    run = add("run", _run, "run every question against the chosen variants")
    run.add_argument("--out", required=True, help="new folder for the results")
    run.add_argument("--variants", default="".join(VARIANTS_BY_KEY))
    answer = add("answer", _answer, "answer with RAG and long context, then grade")
    answer.add_argument("--run", required=True, help="folder written by run")
    report = add("report", _report, "write summary.json and report.md")
    report.add_argument("--run", required=True, help="folder written by run")
    return parser.parse_args(argv)


if __name__ == "__main__":
    sys.exit(main())
