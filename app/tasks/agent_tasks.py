"""The Celery task that runs an agent loop in the background.

The task is synchronous (Celery's model); it drives the async agent loop with
``asyncio.run`` inside a fresh event loop per task. The worker uses a
``NullPool`` engine (see ``app/db/base.py``) so asyncpg connections are never
reused across loops.

Failure handling:
* Transient infra errors (Redis/DB connectivity) → ``self.retry`` with
  exponential backoff.
* Any other unhandled exception → mark the run FAILED and record the error as a
  ``RunStep`` so it shows up in the trace.
Idempotency is enforced inside ``run_agent`` via an atomic QUEUED→RUNNING claim.
"""
from __future__ import annotations

import asyncio

from app.agent.runner import _publish  # reuse the pub/sub helper
from app.core.logging import get_logger
from app.core.redis_client import active_runs_key, get_redis_client
from app.db.base import WorkerSessionLocal
from app.models.agent import AgentRun, RunStatus, RunStep
from app.tasks.celery_app import celery_app

log = get_logger("agentcore.tasks")


@celery_app.task(
    bind=True,
    name="execute_agent_run",
    max_retries=3,
)
def execute_agent_run(self, run_id: str) -> None:
    from app.agent.runner import run_agent

    try:
        asyncio.run(run_agent(run_id))
    except (ConnectionError, TimeoutError) as exc:
        # Transient — back off and retry.
        countdown = 2 ** self.request.retries
        log.warning("task_retry", run_id=run_id, error=str(exc), countdown=countdown)
        raise self.retry(exc=exc, countdown=countdown)
    except Exception as exc:  # noqa: BLE001
        log.error("task_failed", run_id=run_id, error=str(exc))
        asyncio.run(_mark_failed(run_id, str(exc)))
    finally:
        asyncio.run(_release_slot(run_id))


async def _mark_failed(run_id: str, error: str) -> None:
    redis = get_redis_client()
    async with WorkerSessionLocal() as db:
        run = await db.get(AgentRun, run_id)
        if run is None or run.status.is_terminal:
            return
        run.status = RunStatus.FAILED
        db.add(RunStep(run_id=run_id, step_type="error", payload={"error": error}))
        await db.commit()
        await _publish(redis, run_id, {"step_type": "done", "status": "failed"})


async def _release_slot(run_id: str) -> None:
    """Decrement the user's active-run counter once the task is done."""
    redis = get_redis_client()
    async with WorkerSessionLocal() as db:
        run = await db.get(AgentRun, run_id)
        if run is None:
            return
        session = await run.awaitable_attrs.session
    if session is None:
        return
    key = active_runs_key(session.user_id)
    val = await redis.decr(key)
    if val < 0:
        await redis.set(key, 0)
