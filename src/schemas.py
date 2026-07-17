from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class DocumentMetadata:
    document_id: str
    filename: str
    extension: str
    file_size: int
    created_at: datetime
    modified_at: datetime
    source_path: str
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class DocumentElement:
    text: str
    metadata: dict[str, Any]
    element_type: str = "text"


@dataclass(slots=True)
class Document:
    metadata: DocumentMetadata
    elements: list[DocumentElement]

    @property
    def text(self) -> str:
        return "\n\n".join(element.text for element in self.elements if element.text)


@dataclass(slots=True)
class Chunk:
    chunk_id: str
    document_id: str
    text: str
    metadata: dict[str, Any]


@dataclass(slots=True)
class RetrievalResult:
    chunk: Chunk
    score: float
    rank: int
    retrieval_strategy: str


def document_id_for_path(path: Path) -> str:
    stat = path.stat()
    return f"{path.stem}-{stat.st_size}-{int(stat.st_mtime)}"

