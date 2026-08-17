"""Agent session CRUD. Every query is scoped to the authenticated user."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, status
from sqlalchemy import select

from app.core.dependencies import CurrentUser, DbDep
from app.models.agent import AgentSession
from app.schemas.agent import (
    RunSummary,
    SessionCreate,
    SessionDetail,
    SessionOut,
)

router = APIRouter(prefix="/sessions", tags=["sessions"])


async def _get_owned_session(db, user, session_id: str) -> AgentSession:
    """Load a session or raise 404 (also hides other users' sessions)."""
    session = await db.get(AgentSession, session_id)
    if session is None or session.user_id != user.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Session not found"
        )
    return session


@router.get("", response_model=list[SessionOut], summary="List the caller's sessions")
async def list_sessions(user: CurrentUser, db: DbDep) -> list[AgentSession]:
    result = await db.scalars(
        select(AgentSession)
        .where(AgentSession.user_id == user.id)
        .order_by(AgentSession.created_at.desc())
    )
    return list(result)


@router.post(
    "",
    response_model=SessionOut,
    status_code=status.HTTP_201_CREATED,
    summary="Create a session (validates tools_enabled against the registry)",
    responses={422: {"description": "Unknown tool requested"}},
)
async def create_session(
    payload: SessionCreate, user: CurrentUser, db: DbDep
) -> AgentSession:
    session = AgentSession(
        user_id=user.id,
        name=payload.name,
        system_prompt=payload.system_prompt,
        tools_enabled=payload.tools_enabled,
    )
    db.add(session)
    await db.commit()
    await db.refresh(session)
    return session


@router.get(
    "/{session_id}",
    response_model=SessionDetail,
    summary="Session detail including recent run summaries",
    responses={404: {"description": "Session not found"}},
)
async def get_session(session_id: str, user: CurrentUser, db: DbDep) -> SessionDetail:
    session = await _get_owned_session(db, user, session_id)
    runs = sorted(session.runs, key=lambda r: r.created_at, reverse=True)[:10]
    return SessionDetail(
        id=session.id,
        name=session.name,
        system_prompt=session.system_prompt,
        tools_enabled=session.tools_enabled,
        created_at=session.created_at,
        recent_runs=[RunSummary.model_validate(r) for r in runs],
    )


@router.delete(
    "/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a session and all associated runs",
    responses={404: {"description": "Session not found"}},
)
async def delete_session(session_id: str, user: CurrentUser, db: DbDep):
    session = await _get_owned_session(db, user, session_id)
    await db.delete(session)
    await db.commit()
