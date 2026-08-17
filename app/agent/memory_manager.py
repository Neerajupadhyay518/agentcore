"""Memory manager — short-term (Redis) + long-term (pgvector).

* **Short-term** is a per-session rolling window of chat turns in a Redis list.
  Newest turns are ``LPUSH``ed and the list is ``LTRIM``med to the last 20, so
  context never grows unbounded (the loop reads back the last 10).
* **Long-term** is a per-user store of embedded facts in Postgres. Retrieval is
  a pgvector cosine-distance query scoped to the owning user — that ``user_id``
  filter is what keeps one user's memories from ever leaking into another's.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import redis.asyncio as aioredis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.redis_client import short_term_key
from app.models.memory import LongTermMemory

SHORT_TERM_MAX_TURNS = 20


@dataclass
class MemoryHit:
    memory: LongTermMemory
    distance: float

    @property
    def score(self) -> float:
        # Cosine distance in [0, 2]; convert to a friendlier similarity.
        return 1.0 - self.distance


class MemoryManager:
    def __init__(
        self,
        session: AsyncSession,
        redis: aioredis.Redis,
        provider: Any,  # LLMProvider
    ) -> None:
        self.db = session
        self.redis = redis
        self.provider = provider

    # ── Short-term (Redis) ──
    async def push_turn(self, session_id: str, user_message: str, answer: str) -> None:
        turn = json.dumps({"user": user_message, "assistant": answer})
        key = short_term_key(session_id)
        await self.redis.lpush(key, turn)
        await self.redis.ltrim(key, 0, SHORT_TERM_MAX_TURNS - 1)

    async def get_recent(self, session_id: str, n: int = 10) -> list[dict[str, str]]:
        """Return the last ``n`` turns as a chronological OpenAI messages list."""
        raw = await self.redis.lrange(short_term_key(session_id), 0, n - 1)
        messages: list[dict[str, str]] = []
        for item in reversed(raw):  # LPUSH stores newest first → reverse
            try:
                turn = json.loads(item)
            except json.JSONDecodeError:
                continue
            messages.append({"role": "user", "content": turn.get("user", "")})
            messages.append({"role": "assistant", "content": turn.get("assistant", "")})
        return messages

    # ── Long-term (pgvector) ──
    async def add_memory(
        self, user_id: str, content: str, source_run_id: str | None = None
    ) -> str:
        embedding = await self.provider.embed(content)
        mem = LongTermMemory(
            user_id=user_id,
            content=content,
            embedding=embedding,
            source_run_id=source_run_id,
        )
        self.db.add(mem)
        await self.db.commit()
        await self.db.refresh(mem)
        return mem.id

    async def search(self, user_id: str, query: str, k: int = 3) -> list[MemoryHit]:
        """Top-``k`` semantically similar memories for a user (cosine distance)."""
        embedding = await self.provider.embed(query)
        distance = LongTermMemory.embedding.cosine_distance(embedding)
        stmt = (
            select(LongTermMemory, distance.label("distance"))
            .where(LongTermMemory.user_id == user_id)
            .order_by(distance)
            .limit(k)
        )
        rows = await self.db.execute(stmt)
        return [MemoryHit(memory=mem, distance=float(dist)) for mem, dist in rows.all()]
