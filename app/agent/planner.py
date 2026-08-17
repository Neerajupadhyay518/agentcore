"""LLM abstraction — the single place the agent talks to a model.

Two interchangeable providers implement the same interface:

* ``OpenAIProvider`` — real ``gpt-4o-mini`` chat + ``text-embedding-3-small``
  embeddings via the async OpenAI SDK.
* ``MockProvider`` — a deterministic fake that drives the *entire* agent loop
  (multi-tool ReAct sequence + embeddings) with no network and no API key.
  This is what lets ``docker-compose up`` and the test suite run offline.

The provider is chosen by ``settings.llm_provider`` and injected into the
runner, so nothing else in the codebase depends on OpenAI directly.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from app.core.config import settings


@dataclass
class ToolCall:
    """A single tool the model wants to invoke."""

    id: str
    name: str
    arguments: str  # JSON string, per the OpenAI tool-calling contract


@dataclass
class ChatResult:
    """Normalised result of one chat completion."""

    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tokens_used: int = 0

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


class LLMProvider(Protocol):
    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
    ) -> ChatResult: ...

    async def embed(self, text: str) -> list[float]: ...


# ─────────────────────────────────────────────────────────────────────────
# Real OpenAI
# ─────────────────────────────────────────────────────────────────────────
class OpenAIProvider:
    def __init__(self) -> None:
        from openai import AsyncOpenAI

        self._client = AsyncOpenAI(api_key=settings.openai_api_key)

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
    ) -> ChatResult:
        kwargs: dict[str, Any] = {
            "model": settings.openai_chat_model,
            "messages": messages,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice

        resp = await self._client.chat.completions.create(**kwargs)
        choice = resp.choices[0].message
        tool_calls = [
            ToolCall(id=tc.id, name=tc.function.name, arguments=tc.function.arguments)
            for tc in (choice.tool_calls or [])
        ]
        tokens = resp.usage.total_tokens if resp.usage else 0
        return ChatResult(
            content=choice.content, tool_calls=tool_calls, tokens_used=tokens
        )

    async def embed(self, text: str) -> list[float]:
        resp = await self._client.embeddings.create(
            model=settings.openai_embedding_model, input=text
        )
        return resp.data[0].embedding


# ─────────────────────────────────────────────────────────────────────────
# Deterministic mock
# ─────────────────────────────────────────────────────────────────────────
class MockProvider:
    """A scripted LLM that produces a realistic ReAct trace offline.

    Given the user's message and the session's enabled tools it builds a small
    plan, emits one tool call per loop iteration, then returns a plain-text
    final answer once the plan is exhausted — exactly the shape the runner
    expects from a real model.
    """

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
    ) -> ChatResult:
        enabled = {
            t["function"]["name"] for t in (tools or []) if "function" in t
        }
        user_message = _last_user_message(messages)
        tool_results = [m for m in messages if m.get("role") == "tool"]

        # Nested call (e.g. summarise_text) passes no tools → answer directly.
        if tools and enabled:
            plan = _build_plan(user_message, enabled)
            idx = len(tool_results)
            if idx < len(plan):
                name, args = plan[idx]
                return ChatResult(
                    content=None,
                    tool_calls=[
                        ToolCall(
                            id=f"call_{idx}",
                            name=name,
                            arguments=json.dumps(args),
                        )
                    ],
                    tokens_used=42,
                )

        return ChatResult(
            content=_compose_answer(user_message, tool_results, bool(tools)),
            tokens_used=30,
        )

    async def embed(self, text: str) -> list[float]:
        """Stable pseudo-random unit vector seeded by the text hash.

        Deterministic, so the same fact always embeds to the same point and
        cosine search behaves sensibly in demos and tests.
        """
        seed = int(hashlib.sha256(text.encode()).hexdigest(), 16) % (2**32)
        rng = random.Random(seed)
        vec = [rng.gauss(0, 1) for _ in range(settings.embedding_dim)]
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]


# ── Mock planning helpers ──
def _last_user_message(messages: list[dict[str, Any]]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            return str(m.get("content") or "")
    return ""


def _build_plan(text: str, enabled: set[str]) -> list[tuple[str, dict]]:
    """Pick tools to call based on simple keyword heuristics."""
    low = text.lower()
    plan: list[tuple[str, dict]] = []
    if "web_search" in enabled and any(
        k in low for k in ["population", "search", "who", "what is", "current", "find", "latest"]
    ):
        plan.append(("web_search", {"query": text}))
    if "calculator" in enabled and any(
        k in low for k in ["%", "percent", "calculate", "plus", "minus", "times", "divided", "sum", "average", "*", "+", "-", "/"]
    ):
        plan.append(("calculator", {"expression": _guess_expression(low)}))
    if "get_current_datetime" in enabled and any(
        k in low for k in ["time", "date", "today", "now", "current datetime"]
    ):
        plan.append(("get_current_datetime", {}))
    if "summarise_text" in enabled and any(
        k in low for k in ["summar", "tl;dr", "shorten", "condense"]
    ):
        plan.append(("summarise_text", {"text": text, "max_words": 50}))
    if "remember_fact" in enabled and any(
        k in low for k in ["remember", "note that", "save", "don't forget", "keep in mind"]
    ):
        plan.append(("remember_fact", {"fact": text}))
    return plan


def _guess_expression(low: str) -> str:
    """Produce a safe arithmetic string for the calculator in mock mode."""
    # Direct arithmetic like "12 * (3 + 4)".
    m = re.search(r"[\d\.\s]+[-+*/][\d\.\s()+\-*/]+", low)
    if m:
        return m.group(0).strip()
    # "15% of <something>": approximate against a stand-in population.
    pct = re.search(r"(\d+(?:\.\d+)?)\s*%", low)
    if pct:
        return f"{float(pct.group(1)) / 100} * 3600000"
    return "2 + 2"


def _compose_answer(
    user_message: str, tool_results: list[dict[str, Any]], had_tools: bool
) -> str:
    if not had_tools:
        # Nested summarisation call: return a trimmed version of the input.
        words = user_message.split()
        return " ".join(words[:50])
    if tool_results:
        last = str(tool_results[-1].get("content") or "")
        return (
            "Here is my final answer based on the tools I used. "
            f"Most recent tool result: {last}"
        )
    return f"You said: {user_message}. I have no tools to call, so here is my direct reply."


# ── Factory ──
def get_provider() -> LLMProvider:
    return MockProvider() if settings.is_mock_llm else OpenAIProvider()
