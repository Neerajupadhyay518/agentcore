"""Shared async Redis client.

A single connection pool is reused across the app (memory, rate-limit,
pub/sub) and inside the Celery worker. ``decode_responses=True`` so we work
with ``str`` everywhere and json-encode payloads ourselves.
"""
from __future__ import annotations

import redis.asyncio as aioredis

from app.core.config import settings

_pool: aioredis.ConnectionPool | None = None


def get_redis_client() -> aioredis.Redis:
    """Return a Redis client backed by a lazily-created shared pool."""
    global _pool
    if _pool is None:
        _pool = aioredis.ConnectionPool.from_url(
            settings.redis_url, decode_responses=True
        )
    return aioredis.Redis(connection_pool=_pool)


def run_channel(run_id: str) -> str:
    """Pub/sub channel name for a run's live step stream."""
    return f"run:{run_id}"


def short_term_key(session_id: str) -> str:
    """Redis list key holding a session's recent chat turns."""
    return f"stm:{session_id}"


def active_runs_key(user_id: str) -> str:
    """Redis counter key for a user's in-flight (queued/running) runs."""
    return f"active_runs:{user_id}"


def cancel_flag_key(run_id: str) -> str:
    """Redis key set when a run is cancelled, polled by the loop."""
    return f"cancel:{run_id}"
