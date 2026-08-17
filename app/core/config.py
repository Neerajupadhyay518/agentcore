"""Application settings loaded from the environment (Pydantic v2).

A single cached `Settings` instance is shared across the app, the Celery
worker, and the tests. `LLM_PROVIDER=mock` is the default so the whole system
boots and runs end-to-end without an OpenAI key.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ── LLM ──
    llm_provider: Literal["mock", "openai"] = "mock"
    openai_api_key: str = "sk-changeme"
    openai_chat_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    # ── Datastores ──
    # asyncpg URL used by the app + worker; psycopg2 URL used by Alembic.
    database_url: str = "postgresql+asyncpg://agent:agent@localhost:5432/agentcore"
    sync_database_url: str = "postgresql+psycopg2://agent:agent@localhost:5432/agentcore"
    redis_url: str = "redis://localhost:6379/0"

    # ── Auth ──
    jwt_secret: str = "dev-insecure-secret-change-me"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 30

    # ── Agent tuning ──
    max_iterations: int = 10
    tool_timeout_seconds: float = 5.0
    max_active_runs: int = 10

    @property
    def is_mock_llm(self) -> bool:
        return self.llm_provider == "mock"


@lru_cache
def get_settings() -> Settings:
    """Cached accessor so env parsing happens once per process."""
    return Settings()


settings = get_settings()
