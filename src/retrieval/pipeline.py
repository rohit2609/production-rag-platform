from __future__ import annotations

import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.chunking import ChunkerFactory
from src.config import Settings
from src.embeddings import create_embedding_provider
from src.ingestion import DocumentDiscovery, IngestionRouter
from src.monitoring.metrics import MetricsRegistry
from src.preprocessing import DocumentCleaner
from src.reranking.reranker import SimilarityReranker
from src.retrieval.text import tokenize
from src.retrieval.vector_store import VectorStore
from src.schemas import Chunk, Document, RetrievalResult


class RAGPipeline:
    def __init__(
        self,
        settings: Settings,
        vector_store: VectorStore | None = None,
        metrics: MetricsRegistry | None = None,
    ) -> None:
        self.settings = settings
        self.discovery = DocumentDiscovery(settings.data_dir)
        self.ingestion = IngestionRouter()
        self.cleaner = DocumentCleaner()
        self.chunker = ChunkerFactory.create(settings.chunk_strategy, settings.chunk_size, settings.chunk_overlap)
        self.embedding_provider = create_embedding_provider(settings)
        self.vector_store = vector_store or VectorStore(settings.vector_dir)
        self.reranker = SimilarityReranker()
        self.metrics = metrics or MetricsRegistry()

    def discover(self) -> list[dict[str, Any]]:
        return [asdict(document) for document in self.discovery.scan()]

    def ingest_path(self, path: Path | str) -> list[Chunk]:
        document = self.cleaner.clean(self.ingestion.ingest(Path(path)))
        chunks = self.chunker.chunk(document)
        vectors = self.embedding_provider.embed_texts([chunk.text for chunk in chunks])
        self.vector_store.add(chunks, vectors)
        self.metrics.increment("documents_indexed")
        self.metrics.increment("chunks_indexed", len(chunks))
        return chunks

    def ingest_document(self, document: Document) -> list[Chunk]:
        cleaned = self.cleaner.clean(document)
        chunks = self.chunker.chunk(cleaned)
        vectors = self.embedding_provider.embed_texts([chunk.text for chunk in chunks])
        self.vector_store.add(chunks, vectors)
        return chunks

    def index_data_dir(self) -> int:
        self.vector_store.clear()
        count = 0
        for metadata in self.discovery.scan():
            self.ingest_path(metadata.source_path)
            count += 1
        self.vector_store.save()
        return count

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
        hybrid: bool = True,
    ) -> list[RetrievalResult]:
        started = time.perf_counter()
        self.vector_store.load()
        query_vector = self.embedding_provider.embed_texts([query])[0]
        dense = self.vector_store.search(query_vector, top_k or self.settings.top_k, filters)
        if hybrid:
            sparse = self._sparse_search(query, top_k or self.settings.top_k, filters)
            results = reciprocal_rank_fusion([dense, sparse])
        else:
            results = dense
        reranked = self.reranker.rerank(query, results, self.settings.rerank_top_k)
        self.metrics.observe("retrieval_latency_ms", (time.perf_counter() - started) * 1000)
        self.metrics.increment("queries")
        if reranked:
            self.metrics.increment("retrieval_hits")
        return reranked

    def _sparse_search(
        self, query: str, top_k: int, filters: dict[str, Any] | None = None
    ) -> list[RetrievalResult]:
        query_terms = Counter(tokenize(query))
        scored: list[tuple[Chunk, float]] = []
        for chunk in self.vector_store.chunks:
            if filters and any(chunk.metadata.get(key) != value for key, value in filters.items()):
                continue
            terms = Counter(tokenize(chunk.text))
            score = sum(min(count, terms.get(term, 0)) for term, count in query_terms.items())
            if score:
                scored.append((chunk, float(score)))
        scored.sort(key=lambda item: item[1], reverse=True)
        return [
            RetrievalResult(chunk=chunk, score=score, rank=index + 1, retrieval_strategy="sparse")
            for index, (chunk, score) in enumerate(scored[:top_k])
        ]


def reciprocal_rank_fusion(result_sets: list[list[RetrievalResult]], k: int = 60) -> list[RetrievalResult]:
    by_chunk: dict[str, tuple[RetrievalResult, float]] = {}
    for result_set in result_sets:
        for result in result_set:
            score = 1.0 / (k + result.rank)
            existing = by_chunk.get(result.chunk.chunk_id)
            if existing:
                by_chunk[result.chunk.chunk_id] = (existing[0], existing[1] + score)
            else:
                by_chunk[result.chunk.chunk_id] = (result, score)
    fused = sorted(by_chunk.values(), key=lambda item: item[1], reverse=True)
    return [
        RetrievalResult(
            chunk=result.chunk,
            score=score,
            rank=index + 1,
            retrieval_strategy="hybrid_rrf",
        )
        for index, (result, score) in enumerate(fused)
    ]
