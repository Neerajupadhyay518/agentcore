"""Server-Sent Events stream of a run's steps as they happen.

The handler subscribes to the run's Redis pub/sub channel and relays each
published event as an SSE ``data:`` frame. Any steps already persisted when the
client connects are replayed first, so a late subscriber still sees the whole
trace. On completion (or if the run was already finished) a terminal ``done``
frame is emitted and the stream closes. Client disconnects are handled
silently — the generator unsubscribes and exits without logging an error.
"""
from __future__ import annotations

import json

from fastapi import APIRouter, Request, status
from sqlalchemy import select
from starlette.responses import StreamingResponse

from app.core.dependencies import CurrentUser, DbDep, RedisDep
from app.core.logging import get_logger
from app.core.redis_client import run_channel
from app.models.agent import RunStep
from app.routers.runs import _get_owned_run

router = APIRouter(tags=["runs"])
log = get_logger("agentcore.stream")


def _frame(event: dict) -> str:
    return f"data: {json.dumps(event)}\n\n"


@router.get(
    "/runs/{run_id}/stream",
    summary="SSE stream of run steps in real-time",
    responses={
        200: {"content": {"text/event-stream": {}}},
        404: {"description": "Run not found"},
    },
)
async def stream_run(
    run_id: str, request: Request, user: CurrentUser, db: DbDep, redis: RedisDep
):
    run = await _get_owned_run(db, user, run_id)

    # Snapshot already-persisted steps and terminal state up front.
    persisted = list(
        await db.scalars(
            select(RunStep)
            .where(RunStep.run_id == run_id)
            .order_by(RunStep.occurred_at)
        )
    )
    already_done = run.status.is_terminal
    done_status = run.status.value if already_done else None

    async def event_generator():
        pubsub = redis.pubsub()
        await pubsub.subscribe(run_channel(run_id))
        try:
            # 1) Replay history for late joiners.
            for step in persisted:
                yield _frame({"step_type": step.step_type, "payload": step.payload})

            if already_done:
                yield _frame({"step_type": "done", "status": done_status})
                return

            # 2) Follow live events until 'done' or the client leaves.
            while True:
                if await request.is_disconnected():
                    break
                message = await pubsub.get_message(
                    ignore_subscribe_messages=True, timeout=1.0
                )
                if message is None:
                    continue
                data = message["data"]
                yield f"data: {data}\n\n"
                try:
                    if json.loads(data).get("step_type") == "done":
                        break
                except json.JSONDecodeError:
                    continue
        finally:
            await pubsub.unsubscribe(run_channel(run_id))
            # aclose() on redis>=5; close() on older clients / fakeredis.
            closer = getattr(pubsub, "aclose", None) or getattr(pubsub, "close", None)
            if closer is not None:
                result = closer()
                if hasattr(result, "__await__"):
                    await result

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        status_code=status.HTTP_200_OK,
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
