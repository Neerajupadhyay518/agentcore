"""The ReAct agent loop — the core of the assessment.

``run_agent(run_id)`` is fully async and self-contained: it loads the run,
assembles context (system prompt + Redis short-term window + pgvector long-term
recall), then repeatedly calls the LLM and dispatches tools until the model
returns a plain answer or the safety cap is hit. Every action is:

1. persisted as an append-only ``RunStep`` (so the trace can be replayed), and
2. published as a JSON event to the run's Redis channel (so the SSE endpoint
   streams it live).

It is called by the Celery task, but takes its dependencies as arguments so
tests can drive it directly with a mock provider and a test DB.
"""
from __future__ import annotations

import json
from typing import Any

import redis.asyncio as aioredis
from sqlalchemy import update
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.agent.memory_manager import MemoryManager
from app.agent.planner import ChatResult, LLMProvider, get_provider
from app.agent.tools import ToolContext, dispatch, schemas_for
from app.core.logging import bind_context, clear_context, get_logger
from app.core.redis_client import (
    cancel_flag_key,
    get_redis_client,
    run_channel,
)
from app.db.base import WorkerSessionLocal
from app.models.agent import AgentRun, AgentSession, RunStatus, RunStep

log = get_logger("agentcore.runner")


# ── Publishing helpers ──
async def _publish(redis: aioredis.Redis, run_id: str, event: dict[str, Any]) -> None:
    await redis.publish(run_channel(run_id), json.dumps(event))


async def _emit_step(
    db,
    redis: aioredis.Redis,
    run_id: str,
    step_type: str,
    payload: dict[str, Any],
) -> None:
    """Persist a RunStep and publish it to the run's live channel."""
    step = RunStep(run_id=run_id, step_type=step_type, payload=payload)
    db.add(step)
    await db.commit()
    await _publish(redis, run_id, {"step_type": step_type, "payload": payload})
    log.info("run_step", step_type=step_type)


async def _is_cancelled(redis: aioredis.Redis, run_id: str) -> bool:
    return bool(await redis.exists(cancel_flag_key(run_id)))


def _assistant_message(result: ChatResult) -> dict[str, Any]:
    """Convert a ChatResult with tool calls into an OpenAI assistant message."""
    return {
        "role": "assistant",
        "content": result.content,
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": tc.arguments},
            }
            for tc in result.tool_calls
        ],
    }


async def run_agent(
    run_id: str,
    *,
    session_maker: async_sessionmaker | None = None,
    redis: aioredis.Redis | None = None,
    provider: LLMProvider | None = None,
) -> str:
    """Execute one agent run to completion. Returns the final answer."""
    session_maker = session_maker or WorkerSessionLocal
    redis = redis or get_redis_client()
    provider = provider or get_provider()

    async with session_maker() as db:
        run = await db.get(AgentRun, run_id)
        if run is None:
            log.warning("run_not_found", run_id=run_id)
            return ""
        # ── Idempotency: a re-delivered run_id must not run twice ──
        if run.status.is_terminal:
            log.info("run_already_terminal", run_id=run_id, status=run.status.value)
            return run.final_answer or ""

        # Atomically claim the run: only the worker that flips QUEUED→RUNNING
        # proceeds; a concurrent/duplicate delivery updates 0 rows and bails.
        claim = await db.execute(
            update(AgentRun)
            .where(AgentRun.id == run_id, AgentRun.status == RunStatus.QUEUED)
            .values(status=RunStatus.RUNNING)
        )
        await db.commit()
        if claim.rowcount == 0:
            log.info("run_already_claimed", run_id=run_id)
            return run.final_answer or ""
        run.status = RunStatus.RUNNING

        session = await db.get(AgentSession, run.session_id)
        if session is None:
            run.status = RunStatus.FAILED
            await db.commit()
            return ""

        bind_context(
            user_id=session.user_id, session_id=session.id, run_id=run_id
        )
        try:
            answer = await _run_loop(db, redis, provider, run, session)
            return answer
        finally:
            clear_context()


async def _run_loop(
    db,
    redis: aioredis.Redis,
    provider: LLMProvider,
    run: AgentRun,
    session: AgentSession,
) -> str:
    from app.core.config import settings

    # Status was already flipped to RUNNING atomically by the caller.
    await _publish(redis, run.id, {"step_type": "status", "payload": {"status": "running"}})

    memory = MemoryManager(db, redis, provider)
    ctx = ToolContext(
        user_id=session.user_id, run_id=run.id, provider=provider, memory=memory
    )

    # ── Step 1: build context ──
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": session.system_prompt or "You are a helpful agent."}
    ]
    hits = await memory.search(session.user_id, run.user_message, k=3)
    if hits:
        remembered = "\n".join(f"- {h.memory.content}" for h in hits)
        messages.append(
            {
                "role": "system",
                "content": f"Relevant things you remember about this user:\n{remembered}",
            }
        )
    messages.extend(await memory.get_recent(session.id, n=10))
    messages.append({"role": "user", "content": run.user_message})

    tool_schemas = schemas_for(session.tools_enabled)
    final_answer = "Max iterations reached"

    for _ in range(settings.max_iterations):
        if await _is_cancelled(redis, run.id):
            return await _finish_cancelled(db, redis, run)

        # ── Step 2: LLM call ──
        result = await provider.chat(
            messages=messages,
            tools=tool_schemas or None,
            tool_choice="auto",
        )
        run.tokens_used += result.tokens_used
        await _emit_step(
            db,
            redis,
            run.id,
            "llm_call",
            {
                "content": result.content,
                "tool_calls": [
                    {"name": tc.name, "arguments": tc.arguments}
                    for tc in result.tool_calls
                ],
                "tokens_used": result.tokens_used,
            },
        )

        # ── Step 4 exit: plain text answer ──
        if not result.has_tool_calls:
            final_answer = result.content or ""
            break

        # ── Step 3: tool dispatch ──
        messages.append(_assistant_message(result))
        for tc in result.tool_calls:
            if await _is_cancelled(redis, run.id):
                return await _finish_cancelled(db, redis, run)

            await _emit_step(
                db, redis, run.id, "tool_call",
                {"tool": tc.name, "arguments": tc.arguments, "call_id": tc.id},
            )
            outcome = await dispatch(tc.name, tc.arguments, ctx)
            step_type = "tool_timeout" if outcome.status == "timeout" else "tool_result"
            await _emit_step(
                db, redis, run.id, step_type,
                {"tool": tc.name, "status": outcome.status, "result": outcome.result},
            )
            messages.append(
                {"role": "tool", "tool_call_id": tc.id, "content": outcome.result}
            )
        # loop back to Step 2

    # ── Step 5: save ──
    run.final_answer = final_answer
    run.status = RunStatus.COMPLETED
    await db.commit()
    await _emit_step(db, redis, run.id, "final_answer", {"final_answer": final_answer})
    await memory.push_turn(session.id, run.user_message, final_answer)
    await _publish(redis, run.id, {"step_type": "done", "status": "completed"})
    log.info("run_completed", tokens_used=run.tokens_used)
    return final_answer


async def _finish_cancelled(db, redis: aioredis.Redis, run: AgentRun) -> str:
    run.status = RunStatus.CANCELLED
    await db.commit()
    await _publish(redis, run.id, {"step_type": "done", "status": "cancelled"})
    log.info("run_cancelled", run_id=run.id)
    return run.final_answer or ""
