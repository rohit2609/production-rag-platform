from __future__ import annotations

import pytest

from src.config import ConfigurationError, Settings


def test_missing_openai_configuration_fails_gracefully(monkeypatch, tmp_path):
    for key in ("OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_EMBEDDING_MODEL"):
        monkeypatch.delenv(key, raising=False)
    env_path = tmp_path / ".env"
    env_path.write_text("")
    with pytest.raises(ConfigurationError, match="Missing required OpenAI configuration"):
        Settings.from_env(env_path, validate_openai=True)


def test_local_embeddings_can_be_enabled_without_secrets(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_ALLOW_LOCAL_EMBEDDINGS", "true")
    settings = Settings.from_env(tmp_path / ".env", validate_openai=False)
    assert settings.allow_local_embeddings is True

