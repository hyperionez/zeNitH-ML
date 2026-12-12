from dataclasses import dataclass

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

HEADERS_TO_SPLIT_ON = [("#", "h1"), ("##", "h2"), ("###", "h3")]
SECTION_KEYS = ("h1", "h2", "h3")
SECTION_SEPARATOR = " > "
MAX_SECTION_CHARACTERS = 500
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


@dataclass(frozen=True)
class Chunk:
    ord: int
    section: str
    content: str


class MarkdownChunker:
    def __init__(self, chunk_characters: int, chunk_overlap: int) -> None:
        self._chunk_characters = chunk_characters
        self._chunk_overlap = chunk_overlap
        self._headers = MarkdownHeaderTextSplitter(
            headers_to_split_on=HEADERS_TO_SPLIT_ON, strip_headers=False
        )
        self._characters = RecursiveCharacterTextSplitter(
            chunk_size=chunk_characters,
            chunk_overlap=chunk_overlap,
            separators=SEPARATORS,
            keep_separator=True,
            strip_whitespace=True,
        )

    @property
    def signature(self) -> str:
        return f"markdown-h3+recursive:{self._chunk_characters}:{self._chunk_overlap}"

    def split(self, body: str) -> list[Chunk]:
        chunks: list[Chunk] = []
        for section_document in self._headers.split_text(body):
            section = _section_title(section_document.metadata)
            for piece in self._characters.split_text(section_document.page_content):
                content = piece.strip()
                if content:
                    chunks.append(
                        Chunk(ord=len(chunks), section=section, content=content)
                    )
        return chunks


def _section_title(metadata: dict[str, object]) -> str:
    parts = [
        str(metadata[key]).strip()
        for key in SECTION_KEYS
        if key in metadata and str(metadata[key]).strip()
    ]
    return SECTION_SEPARATOR.join(parts)[:MAX_SECTION_CHARACTERS]
