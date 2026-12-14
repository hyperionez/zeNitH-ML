import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path, PurePosixPath

from ml_worker.rag.documents import (
    DOCUMENT_SUFFIX,
    DOCUMENT_TYPES,
    DocumentError,
    SourceDocument,
    parse_document,
)

MAX_DATASET_BYTES = 20 * 1024 * 1024
MAX_QUESTION_CHARACTERS = 500
MAX_QUOTE_CHARACTERS = 300
MIN_QUOTE_CHARACTERS = 12


class DatasetError(ValueError):
    pass


class Category(StrEnum):
    SINGLE_FACT = "single_fact"
    MULTI_DOCUMENT = "multi_document"
    PARAPHRASE = "paraphrase"
    EXACT_TERM = "exact_term"
    TIME_BOUND = "time_bound"
    UNANSWERABLE = "unanswerable"


@dataclass(frozen=True)
class CorpusDocument:
    source_path: str
    title: str
    doc_type: str
    asset: str | None
    written_at: str
    body: str
    sources: tuple[str, ...]

    def markdown(self) -> str:
        lines = ["---", f"title: {self.title}"]
        lines.append(f"doc_type: {self.doc_type}")
        if self.asset is not None:
            lines.append(f"asset: {self.asset}")
        lines.append(f"written_at: {self.written_at}")
        lines.append("---")
        lines.append("")
        lines.append(self.body.strip("\n"))
        lines.append("")
        return "\n".join(lines)


@dataclass(frozen=True)
class Evidence:
    source_path: str
    quote: str


@dataclass(frozen=True)
class Question:
    question_id: str
    question: str
    as_of: datetime
    doc_types: tuple[str, ...]
    asset: str | None
    category: Category
    evidence: tuple[Evidence, ...]
    reference_answer: str

    @property
    def answerable(self) -> bool:
        return bool(self.evidence)


@dataclass(frozen=True)
class Dataset:
    documents: tuple[CorpusDocument, ...]
    parsed: dict[str, SourceDocument]
    questions: tuple[Question, ...]


def normalize_text(text: str) -> str:
    return " ".join(text.casefold().split())


def load_dataset(corpus_path: Path, questions_path: Path) -> Dataset:
    documents = tuple(
        _corpus_document(number, record) for number, record in _read_jsonl(corpus_path)
    )
    parsed = _parse_corpus(documents)
    questions = tuple(
        _question(number, record) for number, record in _read_jsonl(questions_path)
    )
    _check_questions(questions, parsed)
    return Dataset(documents=documents, parsed=parsed, questions=questions)


def write_corpus(documents: Sequence[CorpusDocument], directory: Path) -> None:
    if any(directory.iterdir()):
        raise DatasetError(f"{directory} must be empty before the corpus is written")
    root = directory.resolve()
    for document in documents:
        where = f"corpus {document.source_path!r}"
        _check_source_path(where, document.source_path)
        _check_front_matter(where, document)
        target = directory.joinpath(*PurePosixPath(document.source_path).parts)
        if not target.resolve().is_relative_to(root):
            raise DatasetError(f"{where}: source_path leaves {directory}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(document.markdown(), encoding="utf-8", newline="\n")


def evidence_matches(evidence: Evidence, source_path: str, content: str) -> bool:
    return evidence.source_path == source_path and normalize_text(
        evidence.quote
    ) in normalize_text(content)


def _read_jsonl(path: Path) -> Iterable[tuple[int, dict[str, object]]]:
    if path.stat().st_size > MAX_DATASET_BYTES:
        raise DatasetError(f"{path.name} is larger than {MAX_DATASET_BYTES} bytes")
    text = path.read_text(encoding="utf-8-sig")
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError as error:
            raise DatasetError(f"{path.name}:{number}: line is not JSON") from error
        if not isinstance(record, dict):
            raise DatasetError(f"{path.name}:{number}: line is not a JSON object")
        yield number, record


def _corpus_document(number: int, record: dict[str, object]) -> CorpusDocument:
    where = f"corpus:{number}"
    _only_keys(
        where,
        record,
        {"source_path", "title", "doc_type", "asset", "written_at", "body", "sources"},
    )
    source_path = _text(where, record, "source_path")
    _check_source_path(where, source_path)
    doc_type = _text(where, record, "doc_type")
    if doc_type not in DOCUMENT_TYPES:
        raise DatasetError(f"{where}: doc_type {doc_type!r} is not known")
    document = CorpusDocument(
        source_path=source_path,
        title=_text(where, record, "title"),
        doc_type=doc_type,
        asset=_optional_text(where, record, "asset"),
        written_at=_text(where, record, "written_at"),
        body=_text(where, record, "body"),
        sources=tuple(_text_list(where, record, "sources")),
    )
    _check_front_matter(where, document)
    return document


def _check_front_matter(where: str, document: CorpusDocument) -> None:
    fields = {
        "title": document.title,
        "doc_type": document.doc_type,
        "asset": document.asset,
        "written_at": document.written_at,
    }
    for key, value in fields.items():
        if value is not None and _breaks_line(value):
            raise DatasetError(f"{where}: {key} must be one line")


def _breaks_line(value: str) -> bool:
    return len(value.splitlines()) > 1 or value != value.strip()


def _check_source_path(where: str, source_path: str) -> None:
    path = PurePosixPath(source_path)
    if (
        path.is_absolute()
        or "\\" in source_path
        or ":" in source_path
        or _breaks_line(source_path)
        or any(part in {"", ".", ".."} or part.startswith(".") for part in path.parts)
        or not source_path.endswith(DOCUMENT_SUFFIX)
    ):
        raise DatasetError(
            f"{where}: source_path must be a relative POSIX path ending in .md"
        )


def _parse_corpus(documents: Sequence[CorpusDocument]) -> dict[str, SourceDocument]:
    parsed: dict[str, SourceDocument] = {}
    for document in documents:
        if document.source_path in parsed:
            raise DatasetError(f"corpus repeats {document.source_path}")
        try:
            parsed[document.source_path] = parse_document(
                document.source_path, document.markdown().encode("utf-8")
            )
        except DocumentError as error:
            raise DatasetError(f"corpus {error}") from error
    if not parsed:
        raise DatasetError("corpus holds no documents")
    return parsed


def _question(number: int, record: dict[str, object]) -> Question:
    where = f"questions:{number}"
    _only_keys(
        where,
        record,
        {
            "id",
            "question",
            "as_of",
            "doc_types",
            "asset",
            "category",
            "evidence",
            "reference_answer",
        },
    )
    question = _text(where, record, "question")
    if len(question) > MAX_QUESTION_CHARACTERS:
        raise DatasetError(
            f"{where}: question must hold at most {MAX_QUESTION_CHARACTERS} characters"
        )
    try:
        as_of = datetime.fromisoformat(_text(where, record, "as_of"))
    except ValueError as error:
        raise DatasetError(f"{where}: as_of is not an ISO 8601 time") from error
    if as_of.tzinfo is None or as_of.utcoffset() is None:
        raise DatasetError(f"{where}: as_of must carry an offset")
    try:
        category = Category(_text(where, record, "category"))
    except ValueError as error:
        raise DatasetError(f"{where}: category is not known") from error
    doc_types = tuple(sorted(set(_text_list(where, record, "doc_types"))))
    unknown = [doc_type for doc_type in doc_types if doc_type not in DOCUMENT_TYPES]
    if unknown:
        raise DatasetError(f"{where}: doc_types {unknown} are not known")
    asset = _optional_text(where, record, "asset")
    return Question(
        question_id=_text(where, record, "id"),
        question=question,
        as_of=as_of,
        doc_types=doc_types,
        asset=None if asset is None else asset.upper(),
        category=category,
        evidence=tuple(_evidence(where, record)),
        reference_answer=_text(where, record, "reference_answer"),
    )


def _evidence(where: str, record: dict[str, object]) -> list[Evidence]:
    raw = record.get("evidence", [])
    if not isinstance(raw, list):
        raise DatasetError(f"{where}: evidence must be a list")
    items: list[Evidence] = []
    for index, item in enumerate(raw):
        place = f"{where} evidence[{index}]"
        if not isinstance(item, dict):
            raise DatasetError(f"{place}: must be an object")
        _only_keys(place, item, {"source_path", "quote"})
        quote = _text(place, item, "quote")
        if not MIN_QUOTE_CHARACTERS <= len(quote) <= MAX_QUOTE_CHARACTERS:
            raise DatasetError(
                f"{place}: quote must hold {MIN_QUOTE_CHARACTERS} to "
                f"{MAX_QUOTE_CHARACTERS} characters"
            )
        items.append(
            Evidence(source_path=_text(place, item, "source_path"), quote=quote)
        )
    return items


def _check_questions(
    questions: Sequence[Question], parsed: dict[str, SourceDocument]
) -> None:
    seen: set[str] = set()
    for question in questions:
        where = f"question {question.question_id}"
        if question.question_id in seen:
            raise DatasetError(f"{where} is repeated")
        seen.add(question.question_id)
        unanswerable = question.category is Category.UNANSWERABLE
        if unanswerable and question.evidence:
            raise DatasetError(f"{where}: an unanswerable question holds evidence")
        if not unanswerable and not question.evidence:
            raise DatasetError(f"{where}: an answerable question needs evidence")
        for evidence in question.evidence:
            document = parsed.get(evidence.source_path)
            if document is None:
                raise DatasetError(
                    f"{where}: evidence names {evidence.source_path}, not in the corpus"
                )
            if normalize_text(evidence.quote) not in normalize_text(document.body):
                raise DatasetError(f"{where}: quote is not in {evidence.source_path}")
            if document.written_at > question.as_of:
                raise DatasetError(
                    f"{where}: {evidence.source_path} is written after as_of"
                )
            if question.doc_types and document.doc_type not in question.doc_types:
                raise DatasetError(
                    f"{where}: {evidence.source_path} is outside the doc_types filter"
                )
            if question.asset is not None and document.asset != question.asset:
                raise DatasetError(
                    f"{where}: {evidence.source_path} is outside the asset filter"
                )
    if not questions:
        raise DatasetError("questions file holds no questions")


def _only_keys(where: str, record: dict[str, object], allowed: set[str]) -> None:
    extra = sorted(set(record) - allowed)
    if extra:
        raise DatasetError(f"{where}: unknown keys {extra}")


def _text(where: str, record: dict[str, object], key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DatasetError(f"{where}: {key} must be non-empty text")
    if "\x00" in value:
        raise DatasetError(f"{where}: {key} holds a NUL character")
    return value.strip()


def _optional_text(where: str, record: dict[str, object], key: str) -> str | None:
    value = record.get(key)
    if value is None:
        return None
    return _text(where, record, key)


def _text_list(where: str, record: dict[str, object], key: str) -> list[str]:
    value = record.get(key, [])
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise DatasetError(f"{where}: {key} must be a list of non-empty text")
    if any("\x00" in item for item in value):
        raise DatasetError(f"{where}: {key} holds a NUL character")
    return [item.strip() for item in value]
