"""Long-term memory inspection endpoints (list / semantic search / delete)."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import select

from app.agent.memory_manager import MemoryManager
from app.agent.planner import get_provider
from app.core.dependencies import CurrentUser, DbDep, RedisDep
from app.models.memory import LongTermMemory
from app.schemas.memory import MemoryOut, MemorySearchResult

router = APIRouter(prefix="/memory", tags=["memory"])


@router.get(
    "",
    response_model=list[MemoryOut],
    summary="List the caller's long-term memory entries",
)
async def list_memory(user: CurrentUser, db: DbDep) -> list[LongTermMemory]:
    result = await db.scalars(
        select(LongTermMemory)
        .where(LongTermMemory.user_id == user.id)
        .order_by(LongTermMemory.created_at.desc())
    )
    return list(result)


@router.get(
    "/search",
    response_model=list[MemorySearchResult],
    summary="Semantic search over long-term memory (pgvector cosine similarity)",
)
async def search_memory(
    user: CurrentUser,
    db: DbDep,
    redis: RedisDep,
    q: str = Query(..., min_length=1, description="Plain-text query to embed"),
) -> list[MemorySearchResult]:
    manager = MemoryManager(db, redis, get_provider())
    hits = await manager.search(user.id, q, k=5)
    return [
        MemorySearchResult(
            id=h.memory.id,
            content=h.memory.content,
            score=round(h.score, 4),
            created_at=h.memory.created_at,
        )
        for h in hits
    ]


@router.delete(
    "/{memory_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a specific memory entry",
    responses={404: {"description": "Memory not found"}},
)
async def delete_memory(memory_id: str, user: CurrentUser, db: DbDep):
    mem = await db.get(LongTermMemory, memory_id)
    if mem is None or mem.user_id != user.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Memory not found"
        )
    await db.delete(mem)
    await db.commit()
