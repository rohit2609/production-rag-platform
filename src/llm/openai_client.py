from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable

from src.config import Settings
from src.monitoring.metrics import MetricsRegistry
from src.schemas import RetrievalResult


SYSTEM_PROMPT = """You are an enterprise document intelligence assistant.
Answer only from the supplied context. If the context is insufficient, say so.
Always include citations using source filename and page, sheet, row, or section metadata when available."""


@dataclass(slots=True)
class RAGAnswer:
    answer: str
    citations: list[dict[str, object]]
    insufficient_context: bool


class RAGGenerator:
    def __init__(self, settings: Settings, metrics: MetricsRegistry | None = None) -> None:
        settings.validate_openai()
        from openai import OpenAI

        self.settings = settings
        self.client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url)
        self.metrics = metrics or MetricsRegistry()

    def build_messages(self, question: str, results: list[RetrievalResult]) -> list[dict[str, str]]:
        context = "\n\n".join(
            f"[{index}] {citation_label(result)}\n{result.chunk.text}" for index, result in enumerate(results, start=1)
        )
        user_prompt = (
            "Use the context below to answer the question with concise reasoning and citations.\n\n"
            f"Question: {question}\n\nContext:\n{context}"
        )
        return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]

    def generate(self, question: str, results: list[RetrievalResult]) -> RAGAnswer:
        if not results:
            return RAGAnswer(
                answer="I do not have enough retrieved context to answer this question.",
                citations=[],
                insufficient_context=True,
            )
        started = time.perf_counter()
        response = self.client.chat.completions.create(
            model=self.settings.openai_model or "",
            messages=self.build_messages(question, results),
            temperature=0.1,
        )
        answer = response.choices[0].message.content or ""
        self.metrics.observe("generation_latency_ms", (time.perf_counter() - started) * 1000)
        usage = getattr(response, "usage", None)
        if usage:
            self.metrics.increment("prompt_tokens", getattr(usage, "prompt_tokens", 0) or 0)
            self.metrics.increment("completion_tokens", getattr(usage, "completion_tokens", 0) or 0)
        return RAGAnswer(answer=answer, citations=[citation_payload(r) for r in results], insufficient_context=False)

    def stream(self, question: str, results: list[RetrievalResult]) -> Iterable[str]:
        if not results:
            yield "I do not have enough retrieved context to answer this question."
            return
        stream = self.client.chat.completions.create(
            model=self.settings.openai_model or "",
            messages=self.build_messages(question, results),
            temperature=0.1,
            stream=True,
        )
        for event in stream:
            delta = event.choices[0].delta.content
            if delta:
                yield delta


def citation_label(result: RetrievalResult) -> str:
    metadata = result.chunk.metadata
    locator = metadata.get("page") or metadata.get("sheet") or metadata.get("row") or metadata.get("heading")
    suffix = f", locator={locator}" if locator else ""
    return f"source={metadata.get('document', metadata.get('source', 'unknown'))}{suffix}, score={result.score:.3f}"


def citation_payload(result: RetrievalResult) -> dict[str, object]:
    metadata = result.chunk.metadata
    return {
        "chunk_id": result.chunk.chunk_id,
        "document": metadata.get("document"),
        "source": metadata.get("source"),
        "page": metadata.get("page"),
        "sheet": metadata.get("sheet"),
        "row": metadata.get("row"),
        "heading": metadata.get("heading"),
        "score": result.score,
    }

