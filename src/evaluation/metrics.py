from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from src.schemas import RetrievalResult


@dataclass(slots=True)
class EvaluationReport:
    query: str
    context_precision: float
    context_recall: float
    retrieval_precision: float
    retrieval_recall: float
    faithfulness_proxy: float
    answer_relevance_proxy: float
    latency_ms: float

    def save(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))


def evaluate_retrieval(
    query: str,
    results: list[RetrievalResult],
    relevant_chunk_ids: set[str] | None = None,
    latency_ms: float = 0.0,
) -> EvaluationReport:
    retrieved = {result.chunk.chunk_id for result in results}
    relevant = relevant_chunk_ids or retrieved
    true_positive = len(retrieved & relevant)
    precision = true_positive / max(1, len(retrieved))
    recall = true_positive / max(1, len(relevant))
    return EvaluationReport(
        query=query,
        context_precision=precision,
        context_recall=recall,
        retrieval_precision=precision,
        retrieval_recall=recall,
        faithfulness_proxy=precision,
        answer_relevance_proxy=recall,
        latency_ms=latency_ms,
    )

