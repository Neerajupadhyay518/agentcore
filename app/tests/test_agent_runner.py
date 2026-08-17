"""Unit tests for the agent loop (runner.run_agent).

The loop is driven directly with a mock provider + fake Redis + the test DB —
no Celery, no OpenAI.
"""
from __future__ import annotations

from sqlalchemy import select

from app.agent.planner import ChatResult, MockProvider, ToolCall
from app.agent.runner import run_agent
from app.models.agent import AgentRun, AgentSession, RunStatus, RunStep
from app.models.memory import LongTermMemory
from app.models.user import User
from app.tests.conftest import TestSessionLocal


async def _seed(tools: list[str], message: str) -> str:
    """Create a user + session + queued run; return the run id."""
    async with TestSessionLocal() as db:
        user = User(email=f"u-{message[:5]}@x.com", hashed_password="x")
        db.add(user)
        await db.flush()
        session = AgentSession(
            user_id=user.id, name="S", system_prompt="be helpful", tools_enabled=tools
        )
        db.add(session)
        await db.flush()
        run = AgentRun(session_id=session.id, user_message=message)
        db.add(run)
        await db.commit()
        return run.id


async def _steps(run_id: str) -> list[RunStep]:
    async with TestSessionLocal() as db:
        return list(
            await db.scalars(
                select(RunStep).where(RunStep.run_id == run_id).order_by(RunStep.occurred_at)
            )
        )


async def test_happy_path_multi_tool(fake_redis):
    run_id = await _seed(
        ["web_search", "calculator", "remember_fact"],
        "What is 15% of the population of Dubai, and remember that fact?",
    )
    answer = await run_agent(
        run_id, session_maker=TestSessionLocal, redis=fake_redis, provider=MockProvider()
    )
    assert answer

    async with TestSessionLocal() as db:
        run = await db.get(AgentRun, run_id)
        assert run.status == RunStatus.COMPLETED
        assert run.final_answer
        assert run.tokens_used > 0
        # remember_fact should have written a long-term memory.
        mems = list(await db.scalars(select(LongTermMemory)))
        assert len(mems) == 1

    step_types = [s.step_type for s in await _steps(run_id)]
    assert step_types[0] == "llm_call"
    assert "tool_call" in step_types
    assert "tool_result" in step_types
    assert step_types[-1] == "final_answer"


async def test_hallucinated_tool_is_recovered(fake_redis):
    """If the LLM invents a tool name, the dispatcher returns an error the loop
    feeds back — it must not crash."""

    class HallucinatingProvider(MockProvider):
        async def chat(self, messages, tools=None, tool_choice="auto"):
            if not any(m.get("role") == "tool" for m in messages):
                return ChatResult(
                    tool_calls=[ToolCall(id="c1", name="ghost_tool", arguments="{}")],
                    tokens_used=5,
                )
            return ChatResult(content="Recovered and answered.", tokens_used=5)

    run_id = await _seed(["calculator"], "do something")
    answer = await run_agent(
        run_id, session_maker=TestSessionLocal, redis=fake_redis,
        provider=HallucinatingProvider(),
    )
    assert answer == "Recovered and answered."

    steps = await _steps(run_id)
    tool_results = [s for s in steps if s.step_type == "tool_result"]
    assert tool_results
    assert tool_results[0].payload["status"] == "error"


async def test_max_iterations_cap(fake_redis):
    """A model that never stops calling tools hits the safety cap."""

    class LoopingProvider(MockProvider):
        async def chat(self, messages, tools=None, tool_choice="auto"):
            return ChatResult(
                tool_calls=[
                    ToolCall(id="c", name="calculator", arguments='{"expression": "1+1"}')
                ],
                tokens_used=1,
            )

    run_id = await _seed(["calculator"], "loop forever")
    answer = await run_agent(
        run_id, session_maker=TestSessionLocal, redis=fake_redis, provider=LoopingProvider()
    )
    assert answer == "Max iterations reached"
    async with TestSessionLocal() as db:
        run = await db.get(AgentRun, run_id)
        assert run.status == RunStatus.COMPLETED


async def test_idempotent_rerun_does_not_duplicate(fake_redis):
    run_id = await _seed(["calculator"], "calculate 2 + 2 please")
    await run_agent(run_id, session_maker=TestSessionLocal, redis=fake_redis, provider=MockProvider())
    first = len(await _steps(run_id))

    # Second delivery of the same run_id must be a no-op.
    await run_agent(run_id, session_maker=TestSessionLocal, redis=fake_redis, provider=MockProvider())
    second = len(await _steps(run_id))
    assert first == second
