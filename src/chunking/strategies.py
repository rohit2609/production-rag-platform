from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod

from src.schemas import Chunk, Document


class BaseChunker(ABC):
    def __init__(self, chunk_size: int = 900, overlap: int = 150) -> None:
        self.chunk_size = chunk_size
        self.overlap = min(overlap, max(0, chunk_size - 1))

    @abstractmethod
    def split_text(self, text: str) -> list[str]:
        ...

    def chunk(self, document: Document) -> list[Chunk]:
        chunks: list[Chunk] = []
        for element_index, element in enumerate(document.elements):
            for local_index, text in enumerate(self.split_text(element.text)):
                chunk_id = stable_chunk_id(document.metadata.document_id, element_index, local_index, text)
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        document_id=document.metadata.document_id,
                        text=text,
                        metadata={
                            **element.metadata,
                            "document": document.metadata.filename,
                            "extension": document.metadata.extension,
                            "element_type": element.element_type,
                            "element_index": element_index,
                            "chunk_index": local_index,
                            "chunk_id": chunk_id,
                        },
                    )
                )
        return chunks


class FixedSizeChunker(BaseChunker):
    def split_text(self, text: str) -> list[str]:
        step = self.chunk_size - self.overlap
        return [text[index : index + self.chunk_size] for index in range(0, len(text), step) if text[index:].strip()]


class RecursiveCharacterChunker(BaseChunker):
    separators = ["\n\n", "\n", ". ", " ", ""]

    def split_text(self, text: str) -> list[str]:
        return self._split(text.strip(), self.separators)

    def _split(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text] if text else []
        separator = separators[0]
        if separator == "":
            return FixedSizeChunker(self.chunk_size, self.overlap).split_text(text)
        parts = text.split(separator)
        chunks: list[str] = []
        current = ""
        for part in parts:
            candidate = f"{current}{separator}{part}".strip() if current else part.strip()
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    chunks.extend(self._split(current, separators[1:]))
                current = part.strip()
        if current:
            chunks.extend(self._split(current, separators[1:]) if len(current) > self.chunk_size else [current])
        return chunks


class SentenceChunker(BaseChunker):
    def split_text(self, text: str) -> list[str]:
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        return RecursiveCharacterChunker(self.chunk_size, self.overlap)._split("\n".join(sentences), ["\n", " ", ""])


class ParagraphChunker(BaseChunker):
    def split_text(self, text: str) -> list[str]:
        return RecursiveCharacterChunker(self.chunk_size, self.overlap)._split(text, ["\n\n", "\n", " ", ""])


class MarkdownAwareChunker(BaseChunker):
    def split_text(self, text: str) -> list[str]:
        sections = re.split(r"(?=^#{1,6}\s)", text, flags=re.MULTILINE)
        return RecursiveCharacterChunker(self.chunk_size, self.overlap)._split("\n\n".join(sections), ["\n## ", "\n", " ", ""])


class TableAwareChunker(BaseChunker):
    def split_text(self, text: str) -> list[str]:
        if "|" in text:
            return [line for line in text.splitlines() if line.strip()]
        return ParagraphChunker(self.chunk_size, self.overlap).split_text(text)


class SlidingWindowChunker(FixedSizeChunker):
    pass


class SemanticChunker(ParagraphChunker):
    """Boundary-preserving placeholder for semantic chunking without external models."""


class ChunkerFactory:
    strategies = {
        "fixed": FixedSizeChunker,
        "recursive": RecursiveCharacterChunker,
        "sentence": SentenceChunker,
        "paragraph": ParagraphChunker,
        "semantic": SemanticChunker,
        "markdown": MarkdownAwareChunker,
        "table": TableAwareChunker,
        "sliding": SlidingWindowChunker,
    }

    @classmethod
    def create(cls, name: str, chunk_size: int = 900, overlap: int = 150) -> BaseChunker:
        try:
            return cls.strategies[name](chunk_size=chunk_size, overlap=overlap)
        except KeyError as exc:
            raise ValueError(f"Unknown chunking strategy '{name}'. Available: {sorted(cls.strategies)}") from exc


def stable_chunk_id(document_id: str, element_index: int, local_index: int, text: str) -> str:
    digest = hashlib.sha1(f"{document_id}:{element_index}:{local_index}:{text}".encode()).hexdigest()[:16]
    return f"chk-{digest}"

