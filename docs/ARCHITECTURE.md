# Architecture

## Components

```mermaid
flowchart LR
    Client[[Client / Swagger / curl]]

    subgraph API["FastAPI (async, pooled engine)"]
      Auth[/auth/]
      Sessions[/sessions/]
      Runs[/runs/]
      Stream[/runs/:id/stream SSE/]
      Memory[/memory/]
    end

    subgraph Worker["Celery worker (NullPool engine)"]
      Task[execute_agent_run]
      Loop[run_agent — ReAct loop]
    end

    subgraph Data
      PG[(PostgreSQL + pgvector)]
      RD[(Redis)]
    end

    Client -->|JWT| API
    Runs -->|enqueue| RD
    RD -->|broker| Task --> Loop
    Loop -->|LLM + tools| Provider[LLMProvider mock/openai]
    Loop -->|RunSteps| PG
    Loop -->|publish steps| RD
    Stream -->|subscribe run:id| RD
    Sessions --> PG
    Memory --> PG
    Loop -->|short-term LPUSH/LTRIM| RD
    Loop -->|long-term embed+insert| PG
```

**Redis wears four hats:** Celery broker/result backend, short-term memory
(per-session list), the pub/sub bus for SSE, and the rate-limit counter +
cancel flags.

**Postgres holds the system of record:** users, sessions, runs, the append-only
`run_steps` trace, and `long_term_memory` (pgvector).

---

## A run, end to end (what touches Redis vs Postgres, in order)

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant API as FastAPI
    participant PG as Postgres
    participant RD as Redis
    participant W as Celery worker
    participant LLM as LLMProvider

    C->>API: POST /sessions/{id}/run
    API->>PG: INSERT AgentRun(status=QUEUED)
    API->>RD: reserve rate-limit slot (INCR)
    API->>RD: enqueue execute_agent_run(run_id)
    API-->>C: 202 { run_id }  (instant)

    C->>API: GET /runs/{id}/stream
    API->>RD: SUBSCRIBE run:{id}
    API->>PG: replay any persisted steps

    W->>PG: claim QUEUED→RUNNING (atomic)
    W->>RD: get last-10 turns (short-term)
    W->>PG: pgvector top-3 memories
    loop until final answer or 10 iters
        W->>LLM: chat(tool_choice=auto)
        W->>PG: INSERT RunStep(llm_call)
        W->>RD: PUBLISH run:{id} (llm_call)
        RD-->>API: event -> SSE frame -> C
        opt tool_calls
            W->>PG: INSERT RunStep(tool_call, tool_result)
            W->>RD: PUBLISH each step
            W->>PG: (remember_fact) embed + INSERT memory
        end
    end
    W->>PG: UPDATE final_answer, status=COMPLETED
    W->>RD: LPUSH turn (short-term) + PUBLISH done
    RD-->>API: done -> SSE 'done' -> close
    W->>RD: release rate-limit slot (DECR)
```

---

## Key modules

| Concern | Module | Note |
|--------|--------|------|
| Agent loop | `app/agent/runner.py` | The ReAct cycle; the assessment centerpiece |
| LLM abstraction | `app/agent/planner.py` | `OpenAIProvider` + `MockProvider` |
| Tools | `app/agent/tools.py` | `@tool` auto-schema + async dispatcher |
| Memory | `app/agent/memory_manager.py` | Redis short-term + pgvector long-term |
| Background exec | `app/tasks/agent_tasks.py` | `asyncio.run` in a sync Celery task |
| Streaming | `app/routers/stream.py` | Redis pub/sub → SSE, replay + live |
| Isolation | every router | queries scoped by `user_id`; 404 on cross-user |

---

## Why an async loop runs inside a sync Celery task

Celery is synchronous; the stack is async. The task calls
`asyncio.run(run_agent(...))`, creating a fresh event loop per task. asyncpg
connections are loop-bound, so the worker uses a **`NullPool`** engine
(`app/db/base.py`) — one connection per task, never reused across loops. The API
process keeps a normal pooled engine for low-latency request handling. This is
the single most important reliability decision in the codebase.
