"""Run execution: enqueue a background agent run, poll status, view the trace,
and cancel. Rate-limited per user via a Redis counter.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, status
from sqlalchemy import func, select

from app.core.config import settings
from app.core.dependencies import CurrentUser, DbDep, RedisDep
from app.core.redis_client import active_runs_key, cancel_flag_key
from app.models.agent import AgentRun, AgentSession, RunStatus, RunStep
from app.routers.sessions import _get_owned_session
from app.schemas.agent import RunRequest, RunResponse, RunStatusOut, StepOut
from app.tasks.agent_tasks import execute_agent_run
from app.tasks.celery_app import celery_app

router = APIRouter(tags=["runs"])

_ACTIVE = [RunStatus.QUEUED, RunStatus.RUNNING]


async def _get_owned_run(db, user, run_id: str) -> AgentRun:
    """Load a run joined to its session, enforcing ownership (404 otherwise)."""
    run = await db.scalar(
        select(AgentRun)
        .join(AgentSession, AgentRun.session_id == AgentSession.id)
        .where(AgentRun.id == run_id, AgentSession.user_id == user.id)
    )
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Run not found"
        )
    return run


async def _reserve_slot(db, redis, user_id: str) -> None:
    """Enforce the concurrent-run cap.

    The authoritative number of active runs is counted from the DB (no drift),
    used to reconcile a Redis counter that provides the O(1) rate-limit view.
    """
    active = await db.scalar(
        select(func.count())
        .select_from(AgentRun)
        .join(AgentSession, AgentRun.session_id == AgentSession.id)
        .where(AgentSession.user_id == user_id, AgentRun.status.in_(_ACTIVE))
    )
    await redis.set(active_runs_key(user_id), active)
    if active >= settings.max_active_runs:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Too many active runs (limit {settings.max_active_runs}). "
            "Wait for existing runs to finish.",
        )
    await redis.incr(active_runs_key(user_id))


@router.post(
    "/sessions/{session_id}/run",
    response_model=RunResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["sessions"],
    summary="Submit a message; enqueue a background agent run and return run_id",
    responses={
        404: {"description": "Session not found"},
        429: {"description": "Too many active runs"},
    },
)
async def submit_run(
    session_id: str,
    payload: RunRequest,
    user: CurrentUser,
    db: DbDep,
    redis: RedisDep,
) -> RunResponse:
    session = await _get_owned_session(db, user, session_id)
    await _reserve_slot(db, redis, user.id)

    run = AgentRun(session_id=session.id, user_message=payload.message)
    db.add(run)
    await db.commit()
    await db.refresh(run)

    # Enqueue AFTER the row exists so the worker always finds it.
    task = execute_agent_run.delay(run.id)
    run.celery_task_id = task.id
    await db.commit()

    return RunResponse(run_id=run.id, status=run.status)


@router.get(
    "/runs/{run_id}/status",
    response_model=RunStatusOut,
    summary="Poll run status, tokens used, and step count",
    responses={404: {"description": "Run not found"}},
)
async def run_status(run_id: str, user: CurrentUser, db: DbDep) -> RunStatusOut:
    run = await _get_owned_run(db, user, run_id)
    step_count = await db.scalar(
        select(func.count()).select_from(RunStep).where(RunStep.run_id == run_id)
    )
    return RunStatusOut(
        id=run.id,
        status=run.status,
        tokens_used=run.tokens_used,
        step_count=step_count or 0,
        final_answer=run.final_answer,
        created_at=run.created_at,
    )


@router.get(
    "/runs/{run_id}/steps",
    response_model=list[StepOut],
    summary="Full step-by-step trace: LLM calls, tool calls, and results",
    responses={404: {"description": "Run not found"}},
)
async def run_steps(run_id: str, user: CurrentUser, db: DbDep) -> list[RunStep]:
    await _get_owned_run(db, user, run_id)  # ownership check
    result = await db.scalars(
        select(RunStep)
        .where(RunStep.run_id == run_id)
        .order_by(RunStep.occurred_at)
    )
    return list(result)


@router.delete(
    "/runs/{run_id}",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Cancel a queued or running agent run (revokes the Celery task)",
    responses={
        404: {"description": "Run not found"},
        409: {"description": "Run already finished"},
    },
)
async def cancel_run(
    run_id: str, user: CurrentUser, db: DbDep, redis: RedisDep
) -> dict[str, str]:
    run = await _get_owned_run(db, user, run_id)
    if run.status.is_terminal:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Run already {run.status.value}",
        )
    # Cooperative stop: the loop polls this flag between iterations/tool calls.
    await redis.set(cancel_flag_key(run_id), "1", ex=3600)
    # Hard stop: revoke the worker task (SIGUSR1 interrupts a running task).
    if run.celery_task_id:
        celery_app.control.revoke(
            run.celery_task_id, terminate=True, signal="SIGUSR1"
        )
    run.status = RunStatus.CANCELLED
    await db.commit()
    return {"run_id": run_id, "status": run.status.value}
