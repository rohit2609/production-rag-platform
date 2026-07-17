from __future__ import annotations

from src.retrieval.text import tokenize
from src.schemas import RetrievalResult


class SimilarityReranker:
    """Cross-encoder extension point with lexical fallback reranking."""

    def rerank(self, query: str, results: list[RetrievalResult], top_k: int) -> list[RetrievalResult]:
        query_terms = set(tokenize(query))
        rescored: list[RetrievalResult] = []
        for result in results:
            chunk_terms = set(tokenize(result.chunk.text))
            overlap = len(query_terms & chunk_terms) / max(1, len(query_terms))
            score = (0.75 * result.score) + (0.25 * overlap)
            rescored.append(
                RetrievalResult(
                    chunk=result.chunk,
                    score=score,
                    rank=result.rank,
                    retrieval_strategy=f"{result.retrieval_strategy}+fallback_rerank",
                )
            )
        rescored.sort(key=lambda item: item.score, reverse=True)
        return [
            RetrievalResult(
                chunk=result.chunk,
                score=result.score,
                rank=index + 1,
                retrieval_strategy=result.retrieval_strategy,
            )
            for index, result in enumerate(rescored[:top_k])
        ]
