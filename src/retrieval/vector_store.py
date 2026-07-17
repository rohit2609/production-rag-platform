from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from src.schemas import Chunk, RetrievalResult


class VectorStore:
    """Small persistent vector store with a FAISS-compatible abstraction boundary."""

    def __init__(self, persist_dir: Path | str = "vector_db") -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.chunks: list[Chunk] = []
        self.vectors: list[list[float]] = []

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have identical lengths")
        self.chunks.extend(chunks)
        self.vectors.extend(vectors)

    def search(
        self,
        query_vector: list[float],
        top_k: int = 6,
        filters: dict[str, Any] | None = None,
        strategy: str = "dense",
    ) -> list[RetrievalResult]:
        scored: list[tuple[Chunk, float]] = []
        for chunk, vector in zip(self.chunks, self.vectors):
            if filters and not metadata_matches(chunk.metadata, filters):
                continue
            scored.append((chunk, cosine_similarity(query_vector, vector)))
        scored.sort(key=lambda item: item[1], reverse=True)
        return [
            RetrievalResult(chunk=chunk, score=score, rank=index + 1, retrieval_strategy=strategy)
            for index, (chunk, score) in enumerate(scored[:top_k])
        ]

    def save(self) -> Path:
        payload = {
            "chunks": [
                {"chunk_id": c.chunk_id, "document_id": c.document_id, "text": c.text, "metadata": c.metadata}
                for c in self.chunks
            ],
            "vectors": self.vectors,
        }
        path = self.persist_dir / "index.json"
        path.write_text(json.dumps(payload, indent=2))
        return path

    def load(self) -> None:
        path = self.persist_dir / "index.json"
        if not path.exists():
            return
        payload = json.loads(path.read_text())
        self.chunks = [Chunk(**item) for item in payload.get("chunks", [])]
        self.vectors = payload.get("vectors", [])

    def clear(self) -> None:
        self.chunks = []
        self.vectors = []


def cosine_similarity(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left)) or 1.0
    right_norm = math.sqrt(sum(b * b for b in right)) or 1.0
    return dot / (left_norm * right_norm)


def metadata_matches(metadata: dict[str, Any], filters: dict[str, Any]) -> bool:
    return all(metadata.get(key) == value for key, value in filters.items())

