# Review Prep — answers to the 30-minute walkthrough

Pre-answers to every question in the case study's *Review Session Guide*, with
pointers into the code.

---

## Solution Walkthrough

### How does the agent decide to stop looping?
Two conditions (`app/agent/runner.py::_run_loop`):
1. The LLM returns text content with **no** `tool_calls` → that's the final
   answer.
2. The 10-iteration cap (`MAX_ITERATIONS`) is reached → `final_answer = "Max
   iterations reached"`.
No unbounded path exists. See `test_max_iterations_cap`.

### What if the LLM hallucinates a tool name that doesn't exist?
The dispatcher returns a readable error string
(`"Error: unknown tool 'x'. Available tools: [...]"`) as the tool result; the
model self-corrects next turn. The loop never crashes.
See `tools.dispatch` and `test_hallucinated_tool_is_recovered`.

### Trace a single run from POST /run to the SSE stream closing — what touches Redis, what touches Postgres, and in what order?
Full sequence diagram in [ARCHITECTURE.md](ARCHITECTURE.md#a-run-end-to-end).
In short:
1. **POST /run** → Postgres `INSERT AgentRun(QUEUED)`; Redis reserve slot +
   enqueue task; return `run_id` instantly.
2. **GET /stream** → Redis `SUBSCRIBE run:{id}`; Postgres replay of any existing
   steps.
3. **Worker** → Postgres atomic `QUEUED→RUNNING`; Redis read last-10; Postgres
   pgvector top-3.
4. **Each iteration** → Postgres `INSERT RunStep`; Redis `PUBLISH` (relayed to
   the SSE client); `remember_fact` also embeds + `INSERT` into pgvector.
5. **Finish** → Postgres `UPDATE final_answer, COMPLETED`; Redis `LPUSH`
   short-term turn + `PUBLISH done`; SSE emits `done` and closes; Redis `DECR`
   the rate-limit slot.

---

## Deep Dive

### 500 long-term entries — query cost of the pgvector search? What index and why?
Covered in [MEMORY.md](MEMORY.md#indexing--the-500-memories-review-question).
TL;DR: without an index it's an O(N) sequential scan of 500 cosine distances;
this project ships an **HNSW `vector_cosine_ops`** index for ~O(log N) ANN
search that stays fast as N grows, plus a `user_id` btree that prunes to one
user's rows first. IVFFlat is the alternative for very large static datasets.

### Two users submit runs at the same time — shared resources that could conflict? How is isolation enforced at the query level?
No shared **mutable application state**: each Celery task gets its own event
loop (`asyncio.run`) and its own DB connection (`NullPool`), so there are no
cross-request objects to corrupt. Shared infra (Redis, Postgres) is namespaced
by `user_id`/`session_id`. Isolation is enforced by **every query filtering on
the authenticated `user_id`** (sessions directly, runs/steps via a join, memory
directly); cross-user access returns 404. See
`routers/runs.py::_get_owned_run`, `routers/sessions.py::_get_owned_session`,
and `test_session_isolation_between_users`.

### Idempotency / duplicate delivery?
`run_agent` no-ops on already-terminal runs and uses an atomic
`UPDATE ... WHERE status='queued'` claim so only one worker proceeds. See
`test_idempotent_rerun_does_not_duplicate`.

---

## Live Modification — add `get_weather(city: str)`

This is a **~1-minute** change by design (auto-schema registry). In
`app/agent/tools.py`:

```python
@tool
def get_weather(city: str) -> str:
    """Return the current weather for a city."""
    return f"It is 25°C and sunny in {city}."
```

Then include `"get_weather"` in a session's `tools_enabled`. No schema editing,
no dispatcher changes, no migration. The JSON schema is generated from the
signature + docstring; `POST /sessions` validation accepts the new name
automatically because it reads `REGISTRY`.

To prove it end-to-end:
```bash
# after adding the function and restarting the worker
curl -X POST localhost:8000/sessions -H "Authorization: Bearer $TOK" \
  -d '{"name":"Weather","tools_enabled":["get_weather"]}'
```

---

## Where each rubric criterion lives

| Rubric criterion (weight) | Where |
|---|---|
| Agent Orchestration (25%) | `agent/runner.py`, `agent/tools.py` (dispatch+timeout+recovery), `routers/stream.py` |
| FastAPI & API Design (25%) | `routers/*` (DI, async, Pydantic v2, enriched OpenAPI), `core/errors.py` (envelope) |
| Memory & State (20%) | `agent/memory_manager.py`, `models/memory.py` (HNSW), per-user scoping |
| Background Execution (15%) | `tasks/agent_tasks.py` (idempotent, retry/backoff), status polling |
| Code Quality & Tests (15%) | `tests/*` — 31 tests, LLM mocked, 82% coverage |
| Bonus | structlog (`core/logging.py`), rate limit (`routers/runs.py`), cancel (revoke+flag), tool timeout (`tools.dispatch`), OpenAPI enrichment (every route) |
