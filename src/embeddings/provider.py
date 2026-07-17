from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from pathlib import Path

from src.config import ConfigurationError, Settings


class EmbeddingProvider(ABC):
    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...


class OpenAIEmbeddingProvider(EmbeddingProvider):
    def __init__(self, settings: Settings, cache_path: Path | str = "vector_db/embedding_cache.json") -> None:
        settings.validate_openai()
        from openai import OpenAI

        self.model = settings.openai_embedding_model or ""
        self.client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url)
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache = self._load_cache()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        misses: list[str] = []
        for text in texts:
            key = self._key(text)
            if key in self.cache:
                vectors.append(self.cache[key])
            else:
                vectors.append([])
                misses.append(text)
        if misses:
            response = self.client.embeddings.create(model=self.model, input=misses)
            embedded = [item.embedding for item in response.data]
            miss_iter = iter(embedded)
            for index, vector in enumerate(vectors):
                if vector:
                    continue
                text = texts[index]
                next_vector = next(miss_iter)
                self.cache[self._key(text)] = next_vector
                vectors[index] = next_vector
            self._save_cache()
        return vectors

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model}:{text}".encode()).hexdigest()

    def _load_cache(self) -> dict[str, list[float]]:
        if self.cache_path.exists():
            return json.loads(self.cache_path.read_text())
        return {}

    def _save_cache(self) -> None:
        self.cache_path.write_text(json.dumps(self.cache))


class DeterministicEmbeddingProvider(EmbeddingProvider):
    """Offline embedding provider for tests, demos, and CI."""

    def __init__(self, dimensions: int = 128) -> None:
        self.dimensions = dimensions

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in text.lower().split():
            digest = hashlib.sha256(token.encode()).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = sum(value * value for value in vector) ** 0.5 or 1.0
        return [value / norm for value in vector]


def create_embedding_provider(settings: Settings) -> EmbeddingProvider:
    if settings.openai_api_key and settings.openai_embedding_model:
        return OpenAIEmbeddingProvider(settings, settings.vector_dir / "embedding_cache.json")
    if settings.allow_local_embeddings:
        return DeterministicEmbeddingProvider()
    raise ConfigurationError(
        "OpenAI embeddings are not configured. Set OPENAI_API_KEY and OPENAI_EMBEDDING_MODEL "
        "in ./.env, or set RAG_ALLOW_LOCAL_EMBEDDINGS=true for offline development."
    )

