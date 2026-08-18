# NOTES — Design, Decisions, and Trade-offs

This is the document the case study explicitly asks for: **how the agent loop
is designed, the memory strategy, and what I'd improve with more time.**

---

## 1. Agent loop design (`app/agent/runner.py`)

The loop is a classic **ReAct** cycle — *reason → act → observe → repeat* —
implemented as a single fully-async function, `run_agent(run_id)`:

1. **Build context.** Load the session `system_prompt`, pull the last 10 chat
   turns from Redis (short-term memory), and retrieve the top-3 semantically
   relevant facts from pgvector (long-term memory). These are assembled into an
   OpenAI `messages` list, followed by the new user message.
2. **LLM call** with `tool_choice="auto"` and the JSON schemas of *only* the
   session's enabled tools. Recorded as a `RunStep(step_type="llm_call")`.
3. **Tool dispatch.** If the model returns `tool_calls`, each is dispatched
   through the async dispatcher, and both the call and its result are recorded
   as separate `RunStep`s and appended back into `messages`.
4. **Loop** steps 2–3 until the model returns a plain-text answer (no tool
   calls) **or** the 10-iteration safety cap is hit (→ `"Max iterations
   reached"`).
5. **Save.** Write `final_answer`, flip status to `COMPLETED`, and append the
   `(user_message, final_answer)` turn to Redis short-term memory.

**How does the agent decide to stop?** Two conditions: the LLM responds with
content and no `tool_calls`, or the iteration cap is reached. Both are handled
explicitly; there is no way to loop forever.

**What if the LLM hallucinates a tool name?** The dispatcher looks it up in the
registry, finds nothing, and returns a readable error string
(`"Error: unknown tool 'x'. Available tools: [...]"`) which is fed back to the
model as the tool result. The model then self-corrects on the next turn. The
loop never crashes. This is covered by
`test_agent_runner.py::test_hallucinated_tool_is_recovered`.

**Streaming.** Every step is (a) persisted as a `RunStep` and (b) published as
JSON to a Redis pub/sub channel `run:{run_id}`. The SSE endpoint subscribes to
that channel and relays frames live.

---

## 2. The hardest problem: async agent loop inside a sync Celery task

Celery tasks are synchronous, but the entire stack (SQLAlchemy, Redis, OpenAI)
is async. The task drives the loop with `asyncio.run(run_agent(run_id))`, which
creates a **fresh event loop per task**.

The subtle trap: asyncpg connections are bound to the event loop that created
them. A pooled connection reused on a *different* loop raises *"got Future
attached to a different loop."* Fix: the worker uses a dedicated engine with
**`poolclass=NullPool`** (`app/db/base.py::worker_engine`) so every task opens
and closes its own connection. The API process keeps a normal pooled engine.

---

## 3. Tool registry — adding a tool is one function (`app/agent/tools.py`)

A `@tool` decorator registers a function and **auto-generates its OpenAI JSON
schema** by introspecting the signature (type hints → JSON types, params
without defaults → `required`) and the docstring (→ description). There is no
hand-written schema anywhere.

Adding `get_weather(city: str)` from the live-modification exercise is literally:

```python
@tool
def get_weather(city: str) -> str:
    """Return the current weather for a city."""
    return f"It is 25°C and sunny in {city}."
```

...then add `"get_weather"` to a session's `tools_enabled`. Done — ~1 minute.

Tools needing runtime resources (DB, LLM) declare a `ctx: ToolContext`
parameter that is injected at dispatch time and **excluded from the schema**.
Simple tools are sync and run in a thread; I/O tools (`remember_fact`,
`summarise_text`) are `async` and awaited — the dispatcher handles both.

**Error recovery & timeouts.** Every call is wrapped in
`asyncio.wait_for(timeout=5s)` and a blanket `except`. Failures become error
strings (`tool_result` with `status="error"`); timeouts become a
`tool_timeout` step and the loop continues.

---

## 4. Memory strategy (`app/agent/memory_manager.py`)

- **Short-term (Redis):** a per-session list. New turns are `LPUSH`ed and the
  list is `LTRIM`med to the last 20, giving a bounded rolling context window
  (the loop reads back the last 10). Survives process restarts.
- **Long-term (pgvector):** the `remember_fact` tool embeds a fact with
  `text-embedding-3-small` (1536-dim) and inserts it. Retrieval embeds the user
  message and runs `ORDER BY embedding <=> :vec LIMIT 3`, **filtered by
  `user_id`**. That filter is the isolation boundary — one user's memories can
  never surface for another.
- **Index:** an **HNSW** index (`vector_cosine_ops`) keeps approximate-nearest-
  neighbour search fast as memory grows (see `docs/MEMORY.md` for the cost
  analysis the reviewer asks about).

---

## 5. Pluggable LLM provider — testability + keyless demo (`app/agent/planner.py`)

`LLMProvider` is a small protocol with `chat()` and `embed()`. Two
implementations:

- `OpenAIProvider` — real `gpt-4o-mini` + embeddings.
- `MockProvider` — deterministic: it plans a tool sequence from the user
  message and enabled tools, emits one tool call per iteration, then returns a
  final answer; `embed()` returns a stable hash-seeded unit vector.

`LLM_PROVIDER=mock` is the **default**, so `docker compose up` runs the entire
system — loop, tools, embeddings, SSE — with **no API key and zero cost**, and
**tests never touch the network**. Nothing else in the codebase imports OpenAI
directly, so swapping providers is a one-line change.

---

## 6. Security & isolation

- JWT (30-min access tokens), bcrypt password hashing, `get_current_user`
  dependency injected into every protected route.
- **Every** DB query is scoped by `user_id` (sessions, runs via a join, memory).
  Cross-user access returns **404** (not 403) so resource existence isn't
  leaked.

---

## 7. What I'd improve with more time

- **Streaming replay dedup.** The SSE handler replays persisted steps then
  follows live pub/sub; a client connecting mid-run could in theory see a step
  both replayed and live. I'd add a monotonic step sequence and de-dupe on it.
- **Rate-limit counter.** I use an authoritative DB count (reconciled into a
  Redis counter) to avoid drift on revoked tasks. A pure atomic Redis token
  bucket with a reconciler job would be lower-latency at scale.
- **Cancellation.** Cooperative (Redis flag polled between steps) **plus**
  Celery `revoke(terminate=True, signal=SIGUSR1)`. I'd add a signal handler in
  the worker to convert SIGUSR1 into a clean `asyncio.CancelledError` mid-LLM-call.
- **Streaming the LLM tokens** themselves (not just steps) for a nicer UX.
- **Migrations in tests.** Tests build the schema via `create_all` for speed;
  I'd add a CI job that runs the real Alembic migration against a fresh DB to
  catch migration/model drift.
- **Observability.** structlog is wired with contextvars; I'd export metrics
  (per-run latency, tokens, tool error rates) to Prometheus.
- **Retries.** The task retries transient infra errors with backoff; I'd add a
  dead-letter path and surface retry counts on the status endpoint.

---

## 8. Test strategy (`app/tests/`)

- **LLM always mocked**, Redis faked in-memory (`fakeredis`), a real
  **Postgres+pgvector** test DB auto-created so vector/array/JSONB/enum columns
  are genuinely exercised.
- Happy paths **and** failure paths: unknown tool → 422, hallucinated tool
  recovery, tool timeout, max-iteration cap, idempotent re-run, session
  isolation (404), rate-limit 429, cancellation 409.
- **31 tests, 82% line coverage** (target was 75%). Coverage measures application
  code only — `.coveragerc` omits the suite itself and the Alembic scripts, which
  are exercised by `alembic upgrade` in compose rather than by pytest.
