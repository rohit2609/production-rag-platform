from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


class ConfigurationError(RuntimeError):
    """Raised when required runtime configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    openai_api_key: str | None
    openai_model: str | None
    openai_embedding_model: str | None
    openai_base_url: str | None
    vector_store: str = "faiss"
    chunk_strategy: str = "recursive"
    chunk_size: int = 900
    chunk_overlap: int = 150
    top_k: int = 6
    rerank_top_k: int = 4
    upload_max_mb: int = 50
    api_key: str | None = None
    allow_local_embeddings: bool = False
    data_dir: Path = Path("data")
    vector_dir: Path = Path("vector_db")
    output_dir: Path = Path("outputs")

    @classmethod
    def from_env(cls, env_path: str | Path = ".env", validate_openai: bool = True) -> "Settings":
        load_dotenv(env_path)
        settings = cls(
            openai_api_key=os.getenv("OPENAI_API_KEY") or None,
            openai_model=os.getenv("OPENAI_MODEL") or None,
            openai_embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL") or None,
            openai_base_url=os.getenv("OPENAI_BASE_URL") or None,
            vector_store=os.getenv("RAG_VECTOR_STORE", "faiss"),
            chunk_strategy=os.getenv("RAG_CHUNK_STRATEGY", "recursive"),
            chunk_size=int(os.getenv("RAG_CHUNK_SIZE", "900")),
            chunk_overlap=int(os.getenv("RAG_CHUNK_OVERLAP", "150")),
            top_k=int(os.getenv("RAG_TOP_K", "6")),
            rerank_top_k=int(os.getenv("RAG_RERANK_TOP_K", "4")),
            upload_max_mb=int(os.getenv("RAG_UPLOAD_MAX_MB", "50")),
            api_key=os.getenv("RAG_API_KEY") or None,
            allow_local_embeddings=os.getenv("RAG_ALLOW_LOCAL_EMBEDDINGS", "false").lower()
            in {"1", "true", "yes"},
            data_dir=Path(os.getenv("RAG_DATA_DIR", "data")),
            vector_dir=Path(os.getenv("RAG_VECTOR_DIR", "vector_db")),
            output_dir=Path(os.getenv("RAG_OUTPUT_DIR", "outputs")),
        )
        if validate_openai:
            settings.validate_openai()
        return settings

    def validate_openai(self) -> None:
        missing = [
            name
            for name, value in {
                "OPENAI_API_KEY": self.openai_api_key,
                "OPENAI_MODEL": self.openai_model,
                "OPENAI_EMBEDDING_MODEL": self.openai_embedding_model,
            }.items()
            if not value
        ]
        if missing:
            joined = ", ".join(missing)
            raise ConfigurationError(
                f"Missing required OpenAI configuration: {joined}. "
                "Create ./.env from .env.example and set these values."
            )

