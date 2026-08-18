# AgentCore

A backend API that lets users create AI **agent sessions**, submit tasks in
plain English, and watch a **ReAct-style agent** think step-by-step. Every
reasoning step is persisted to Postgres and streamed live to the client over
Server-Sent Events.

> Built for the Delphi Consulting *Backend Engineering — AI Agents* case study.
> Python 3.12 · FastAPI · SQLAlchemy 2 (async) · PostgreSQL + pgvector · Redis ·
> Celery · OpenAI · Pydantic v2.

---

## ⭐ Highlights

- **Fully async** ReAct agent loop (LLM → tools → observe → repeat) with a
  10-iteration safety cap and per-step persistence.
- **Runs entirely without an OpenAI key.** `LLM_PROVIDER=mock` (the default)
  uses a deterministic fake LLM + embeddings so `docker compose up` and the test
  suite run end-to-end, offline, at zero cost. Flip to `openai` for the real
  `gpt-4o-mini`.
- **Auto-generated tool schemas** — adding a tool is one decorated function, no
  hand-written JSON schema.
- **Celery background execution** with idempotent re-queuing, retry/backoff, and
  live status polling.
- **Redis short-term** + **pgvector long-term (HNSW cosine)** memory with strict
  per-user isolation.
- **Real-time SSE** streaming of every step.
- **All 5 bonus items**: structlog JSON logging, per-user rate limiting (429),
  run cancellation (Celery revoke + cooperative stop), tool timeouts, and a
  fully enriched OpenAPI/Swagger UI.
- **31 tests, 82% coverage**, LLM mocked, real Postgres+pgvector exercised.

---

## 🚀 Quick start (one command, no API key)

```bash
docker compose up --build
```

This boots **FastAPI + PostgreSQL(pgvector) + Redis + a Celery worker**, runs
migrations automatically, and serves:

- API + Swagger UI → http://localhost:8000/docs
- Health → http://localhost:8000/health

### See it work end-to-end

```bash
# In another terminal (needs Python + httpx, or run inside the api container):
python scripts/demo.py
```

The demo reproduces the case-study scenario: it registers a user, creates a
*"Research Assistant"* session with `[web_search, calculator, remember_fact]`,
submits *"What is 15% of the current population of Dubai, and remember that
fact?"*, streams the steps live, prints the persisted trace, and searches
long-term memory.

### Use the real OpenAI model instead of the mock

```bash
export LLM_PROVIDER=openai
export OPENAI_API_KEY=sk-...
docker compose up --build
```

---

## 🧪 Tests

```bash
# Inside the running stack (recommended — Postgres is already up):
docker compose exec api pytest

# Or locally against a Postgres+pgvector on localhost:5432 (user/pass agent/agent):
pip install -r requirements.txt
pytest
```

The suite auto-creates an `agentcore_test` database, fakes Redis in-memory, and
**never calls OpenAI**.

---

## 🗺️ API surface

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/auth/register` | Register; returns a JWT access token |
| POST | `/auth/token` | Login (OAuth2 form); returns a JWT |
| GET | `/sessions` | List the caller's sessions |
| POST | `/sessions` | Create a session (validates `tools_enabled`) |
| GET | `/sessions/{id}` | Session detail + recent run summaries |
| DELETE | `/sessions/{id}` | Delete a session + its runs |
| POST | `/sessions/{id}/run` | Submit a message → enqueue run, returns `run_id` |
| GET | `/runs/{id}/status` | Poll status, tokens, step count |
| GET | `/runs/{id}/steps` | Full step-by-step trace |
| GET | `/runs/{id}/stream` | **SSE** stream of steps in real-time |
| DELETE | `/runs/{id}` | Cancel a queued/running run |
| GET | `/memory` | List the caller's long-term memories |
| GET | `/memory/search?q=` | Semantic search (pgvector) |
| DELETE | `/memory/{id}` | Delete a memory entry |

Auth: pass `Authorization: Bearer <token>`. In Swagger, click **Authorize**.

---

## 🧠 How it fits together

```
POST /sessions/{id}/run ──▶ AgentRun(QUEUED) ──▶ Celery enqueue ──▶ returns run_id (instant)
                                                     │
Celery worker ──▶ run_agent()  (async loop via asyncio.run, NullPool engine)
   1. build context: system_prompt + Redis last-10 + pgvector top-3
   2. LLM call (tool_choice=auto)         ─┐  each step:
   3. dispatch tools (5s timeout)          ├─▶  persist RunStep  +  publish to Redis run:{id}
   4. loop ≤10 until plain answer         ─┘
   5. save final_answer, COMPLETED, push turn to Redis

GET /runs/{id}/stream ──▶ subscribe Redis run:{id} ──▶ relay SSE frames ──▶ 'done'
```

Deep dives: **[NOTES.md](NOTES.md)** (design + trade-offs),
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md),
[docs/AGENT_LOOP.md](docs/AGENT_LOOP.md),
[docs/MEMORY.md](docs/MEMORY.md),
[docs/REVIEW_PREP.md](docs/REVIEW_PREP.md).

---

## 📁 Project layout

```
app/
├── main.py              # app factory, lifespan, middleware, error envelope
├── core/                # config, security (JWT), dependencies, logging, errors, redis
├── db/                  # async engine (+ NullPool worker engine), Alembic migrations
├── models/              # User, AgentSession, AgentRun, RunStep, LongTermMemory
├── schemas/             # Pydantic v2 request/response models
├── routers/             # auth, sessions, runs, stream (SSE), memory
├── agent/               # runner (loop), tools (registry+dispatch), planner (LLM), memory_manager
├── tasks/               # celery_app + execute_agent_run task
└── tests/               # conftest + tool/runner/api/memory tests
```

---

## ⚙️ Configuration

Copy `.env.example` → `.env` (compose already sets sane defaults). Key vars:

| Var | Default | Notes |
|-----|---------|-------|
| `LLM_PROVIDER` | `mock` | `mock` (keyless) or `openai` |
| `OPENAI_API_KEY` | — | required only when `LLM_PROVIDER=openai` |
| `DATABASE_URL` | asyncpg URL | app + worker |
| `REDIS_URL` | redis://… | broker, memory, pub/sub |
| `JWT_SECRET` | dev secret | **change in production** |
| `MAX_ITERATIONS` | `10` | agent loop safety cap |
| `TOOL_TIMEOUT_SECONDS` | `5.0` | per tool call |
| `MAX_ACTIVE_RUNS` | `10` | per-user concurrent run cap (429) |
