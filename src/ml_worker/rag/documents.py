import hashlib
import os
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

DOCUMENT_TYPES = frozenset(
    {"thesis", "journal", "philosophy", "research", "ai_analysis"}
)
DOCUMENT_SUFFIX = ".md"
FRONT_MATTER_FENCE = "---"
REQUIRED_KEYS = frozenset({"title", "doc_type", "written_at"})
ALLOWED_KEYS = REQUIRED_KEYS | {"asset"}
MAX_SOURCE_PATH_CHARACTERS = 512
MAX_TITLE_CHARACTERS = 300
MAX_ASSET_CHARACTERS = 32
DATE_ONLY_OFFSET = timezone(timedelta(hours=7))
END_OF_DAY = time(23, 59, 59, 999999)


class DocumentError(ValueError):
    def __init__(self, source_path: str, reason: str) -> None:
        super().__init__(f"{source_path}: {reason}")
        self.source_path = source_path
        self.reason = reason


@dataclass(frozen=True)
class SourceDocument:
    source_path: str
    title: str
    doc_type: str
    asset: str | None
    written_at: datetime
    body: str
    content_hash: bytes


def discover_documents(root: Path) -> list[Path]:
    resolved_root = root.resolve(strict=True)
    if not resolved_root.is_dir():
        raise NotADirectoryError(str(root))
    found: list[Path] = []
    for directory, subdirectories, files in os.walk(resolved_root, followlinks=False):
        subdirectories[:] = sorted(
            name for name in subdirectories if not name.startswith(".")
        )
        for name in files:
            if name.startswith(".") or not name.lower().endswith(DOCUMENT_SUFFIX):
                continue
            path = Path(directory, name)
            if path.is_symlink() or not path.is_file():
                continue
            if not path.resolve().is_relative_to(resolved_root):
                continue
            found.append(path)
    return sorted(found, key=lambda path: relative_source_path(resolved_root, path))


def relative_source_path(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def load_document(root: Path, path: Path, max_bytes: int) -> SourceDocument:
    resolved_root = root.resolve(strict=True)
    resolved_path = _resolve_inside_root(root, resolved_root, path)
    source_path = relative_source_path(resolved_root, resolved_path)
    if len(source_path) > MAX_SOURCE_PATH_CHARACTERS:
        raise DocumentError(source_path, "path is too long")
    with resolved_path.open("rb") as handle:
        raw = handle.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise DocumentError(source_path, f"file is larger than {max_bytes} bytes")
    return parse_document(source_path, raw)


def _resolve_inside_root(root: Path, resolved_root: Path, path: Path) -> Path:
    candidate = path if path.is_absolute() else resolved_root / path
    rejected = DocumentError(path.name, "path is outside the knowledge folder")
    if ".." in candidate.parts:
        raise rejected
    for base in (resolved_root, root.absolute()):
        if not candidate.is_relative_to(base):
            continue
        current = base
        for part in candidate.relative_to(base).parts:
            current = current / part
            if current.is_symlink():
                raise rejected
        break
    else:
        raise rejected
    resolved_path = candidate.resolve(strict=True)
    if not resolved_path.is_relative_to(resolved_root) or not resolved_path.is_file():
        raise rejected
    return resolved_path


def parse_document(source_path: str, raw: bytes) -> SourceDocument:
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise DocumentError(source_path, "file is not valid UTF-8") from error
    if "\x00" in text:
        raise DocumentError(source_path, "file holds a NUL character")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    fields, body = _split_front_matter(source_path, text)
    title = _required(source_path, fields, "title")
    if len(title) > MAX_TITLE_CHARACTERS:
        raise DocumentError(
            source_path, f"title must hold at most {MAX_TITLE_CHARACTERS} characters"
        )
    doc_type = _required(source_path, fields, "doc_type").lower()
    if doc_type not in DOCUMENT_TYPES:
        allowed = ", ".join(sorted(DOCUMENT_TYPES))
        raise DocumentError(source_path, f"doc_type must be one of: {allowed}")
    written_at = _parse_written_at(
        source_path, _required(source_path, fields, "written_at")
    )
    asset = _parse_asset(source_path, fields.get("asset"))
    if not body.strip():
        raise DocumentError(source_path, "document body is empty")
    return SourceDocument(
        source_path=source_path,
        title=title,
        doc_type=doc_type,
        asset=asset,
        written_at=written_at,
        body=body.strip("\n"),
        content_hash=hashlib.sha256(text.encode("utf-8")).digest(),
    )


def _split_front_matter(source_path: str, text: str) -> tuple[dict[str, str], str]:
    lines = text.split("\n")
    if not lines or lines[0].strip() != FRONT_MATTER_FENCE:
        raise DocumentError(source_path, "document must start with a --- front matter")
    try:
        closing = next(
            index
            for index, line in enumerate(lines[1:], start=1)
            if line.strip() == FRONT_MATTER_FENCE
        )
    except StopIteration as error:
        raise DocumentError(
            source_path, "front matter is not closed with ---"
        ) from error
    fields: dict[str, str] = {}
    for line_number, line in enumerate(lines[1:closing], start=2):
        if not line.strip():
            continue
        key, separator, value = line.partition(":")
        key = key.strip()
        if not separator or not key:
            raise DocumentError(
                source_path, f"front matter line {line_number} is not key: value"
            )
        if key not in ALLOWED_KEYS:
            allowed = ", ".join(sorted(ALLOWED_KEYS))
            raise DocumentError(
                source_path,
                f"front matter line {line_number} uses a key that is not one of: {allowed}",
            )
        if key in fields:
            raise DocumentError(source_path, f"front matter key {key} is repeated")
        fields[key] = _unquote(value.strip())
    return fields, "\n".join(lines[closing + 1 :])


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1].strip()
    return value


def _required(source_path: str, fields: dict[str, str], key: str) -> str:
    value = fields.get(key, "").strip()
    if not value:
        raise DocumentError(source_path, f"front matter needs a non-empty {key}")
    return value


def _parse_written_at(source_path: str, value: str) -> datetime:
    try:
        if len(value) == len("YYYY-MM-DD"):
            day = date.fromisoformat(value)
            return datetime.combine(day, END_OF_DAY, DATE_ONLY_OFFSET).astimezone(
                timezone.utc
            )
        moment = datetime.fromisoformat(value)
    except ValueError as error:
        raise DocumentError(
            source_path, "written_at must be YYYY-MM-DD or an ISO 8601 time with offset"
        ) from error
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise DocumentError(source_path, "written_at with a time must carry an offset")
    return moment.astimezone(timezone.utc)


def _parse_asset(source_path: str, value: str | None) -> str | None:
    if value is None or not value.strip():
        return None
    asset = value.strip().upper()
    if len(asset) > MAX_ASSET_CHARACTERS or any(
        character.isspace() for character in asset
    ):
        raise DocumentError(
            source_path,
            f"asset must be one symbol of at most {MAX_ASSET_CHARACTERS} characters",
        )
    return asset
