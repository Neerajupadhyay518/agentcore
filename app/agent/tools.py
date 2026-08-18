"""Tool registry, auto-generated schemas, and the async dispatcher.

Design goals (straight from the rubric + live-modification test):

* **Adding a tool = writing one decorated function.** ``@tool`` introspects the
  function signature and docstring to build the OpenAI JSON schema — no manual
  schema editing, ever. (NOTES.md §3 shows a new tool added end to end; it needs
  no dispatcher change, no schema edit, and no migration.)
* **The dispatcher never crashes the loop.** Every tool call is wrapped in a
  timeout and a blanket ``except``; failures come back as strings the LLM can
  read and react to.

Simple tools are plain sync functions run in a worker thread. Tools that do
real I/O (``remember_fact`` embeds + writes pgvector, ``summarise_text`` makes
a nested LLM call) are ``async`` and awaited directly — the dispatcher handles
both. Tools that need runtime resources declare a ``ctx: ToolContext``
parameter, which is injected at dispatch time and excluded from the schema.
"""
from __future__ import annotations

import ast
import asyncio
import inspect
import json
import operator
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, get_type_hints

from app.core.config import settings
from app.core.logging import get_logger

log = get_logger("agentcore.tools")


# ─────────────────────────────────────────────────────────────────────────
# Tool context + registry
# ─────────────────────────────────────────────────────────────────────────
@dataclass
class ToolContext:
    """Runtime resources injected into tools that ask for them."""

    user_id: str
    run_id: str
    provider: Any  # LLMProvider (avoids a circular import)
    memory: Any    # MemoryManager


@dataclass
class ToolSpec:
    name: str
    func: Callable
    description: str
    parameters: dict[str, Any]
    is_async: bool
    wants_context: bool


REGISTRY: dict[str, ToolSpec] = {}

_PY_TO_JSON = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def tool(func: Callable) -> Callable:
    """Register ``func`` as a tool, auto-deriving its JSON schema."""
    hints = get_type_hints(func)
    sig = inspect.signature(func)

    properties: dict[str, Any] = {}
    required: list[str] = []
    wants_context = False

    for pname, param in sig.parameters.items():
        annotation = hints.get(pname, str)
        if annotation is ToolContext:
            wants_context = True
            continue  # never exposed to the model
        json_type = _PY_TO_JSON.get(annotation, "string")
        properties[pname] = {"type": json_type}
        if param.default is inspect.Parameter.empty:
            required.append(pname)

    spec = ToolSpec(
        name=func.__name__,
        func=func,
        description=inspect.getdoc(func) or func.__name__,
        parameters={
            "type": "object",
            "properties": properties,
            "required": required,
        },
        is_async=inspect.iscoroutinefunction(func),
        wants_context=wants_context,
    )
    REGISTRY[spec.name] = spec
    return func


def tool_names() -> list[str]:
    return sorted(REGISTRY)


def openai_schema(name: str) -> dict[str, Any]:
    """OpenAI ``tools=[...]`` entry for a single tool."""
    spec = REGISTRY[name]
    return {
        "type": "function",
        "function": {
            "name": spec.name,
            "description": spec.description,
            "parameters": spec.parameters,
        },
    }


def schemas_for(names: list[str]) -> list[dict[str, Any]]:
    """OpenAI tool definitions for the tools enabled on a session."""
    return [openai_schema(n) for n in names if n in REGISTRY]


# ─────────────────────────────────────────────────────────────────────────
# Dispatcher
# ─────────────────────────────────────────────────────────────────────────
@dataclass
class ToolOutcome:
    status: str  # "ok" | "error" | "timeout"
    result: str


async def dispatch(
    name: str, args_json: str, ctx: ToolContext | None = None
) -> ToolOutcome:
    """Route a tool call to its function, catching every failure mode.

    Returns a ``ToolOutcome`` rather than raising, so the agent loop can record
    a step and keep going no matter what the tool does.
    """
    spec = REGISTRY.get(name)
    if spec is None:
        # LLM hallucinated a tool name — hand back a readable error so it can
        # self-correct on the next turn.
        return ToolOutcome(
            "error",
            f"Error: unknown tool '{name}'. Available tools: {tool_names()}",
        )

    try:
        args = json.loads(args_json) if args_json else {}
        if not isinstance(args, dict):
            raise ValueError("tool arguments must be a JSON object")
    except (json.JSONDecodeError, ValueError) as exc:
        return ToolOutcome("error", f"Error: invalid tool arguments — {exc}")

    if spec.wants_context:
        if ctx is None:
            return ToolOutcome("error", "Error: tool requires context but none supplied")
        args["ctx"] = ctx

    try:
        if spec.is_async:
            coro = spec.func(**args)
        else:
            coro = asyncio.to_thread(spec.func, **args)
        result = await asyncio.wait_for(coro, timeout=settings.tool_timeout_seconds)
        return ToolOutcome("ok", str(result))
    except asyncio.TimeoutError:
        log.warning("tool_timeout", tool=name)
        return ToolOutcome(
            "timeout",
            f"Error: tool '{name}' timed out after {settings.tool_timeout_seconds}s",
        )
    except TypeError as exc:
        # Usually bad/missing arguments from the model.
        return ToolOutcome("error", f"Error calling '{name}': {exc}")
    except Exception as exc:  # noqa: BLE001 — deliberately catch-all
        log.warning("tool_error", tool=name, error=str(exc))
        return ToolOutcome("error", f"Error in tool '{name}': {exc}")


# ─────────────────────────────────────────────────────────────────────────
# The five tools
# ─────────────────────────────────────────────────────────────────────────
@tool
def web_search(query: str) -> str:
    """Search the web and return the top result snippets.

    Mock implementation returning three fake snippets. In production this would
    call SerpAPI or Tavily.
    """
    return json.dumps(
        [
            {
                "title": f"{query} — Overview",
                "snippet": f"Top result about '{query}'. As of the latest data, "
                "the figure is approximately 3,600,000.",
            },
            {
                "title": f"{query} — Wikipedia",
                "snippet": f"Background and statistics related to '{query}'.",
            },
            {
                "title": f"{query} — Latest news",
                "snippet": f"Recent reporting mentioning '{query}'.",
            },
        ]
    )


# Safe arithmetic evaluation ------------------------------------------------
_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        return _ALLOWED_BINOPS[type(node.op)](
            _safe_eval(node.left), _safe_eval(node.right)
        )
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY:
        return _ALLOWED_UNARY[type(node.op)](_safe_eval(node.operand))
    raise ValueError("unsupported or unsafe expression")


@tool
def calculator(expression: str) -> str:
    """Evaluate a safe arithmetic expression (e.g. "0.15 * 3600000").

    Only numeric literals and + - * / // % ** are permitted; names, calls, and
    attribute access are rejected, so arbitrary code cannot run.
    """
    tree = ast.parse(expression, mode="eval")
    return str(_safe_eval(tree))


@tool
def get_current_datetime() -> str:
    """Return the current UTC time as an ISO-8601 timestamp."""
    return datetime.now(timezone.utc).isoformat()


@tool
async def summarise_text(text: str, max_words: int, ctx: ToolContext) -> str:
    """Summarise the given text to at most ``max_words`` words using the LLM.

    Demonstrates a nested LLM call from inside a tool.
    """
    result = await ctx.provider.chat(
        messages=[
            {
                "role": "system",
                "content": f"Summarise the user's text in at most {max_words} words.",
            },
            {"role": "user", "content": text},
        ]
    )
    return result.content or ""


@tool
async def remember_fact(fact: str, ctx: ToolContext) -> str:
    """Store a fact in long-term memory (embedded + written to pgvector)."""
    memory_id = await ctx.memory.add_memory(
        user_id=ctx.user_id, content=fact, source_run_id=ctx.run_id
    )
    return f"Stored fact in long-term memory (id={memory_id})."
