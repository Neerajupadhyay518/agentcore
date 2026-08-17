# The Agent Loop (deep dive)

Source: [`app/agent/runner.py`](../app/agent/runner.py).

## The ReAct cycle

```mermaid
flowchart TD
    A[Load run + session; atomic QUEUED to RUNNING claim] --> B[Build context]
    B --> C[LLM call - tool_choice=auto]
    C --> D{tool_calls?}
    D -- no --> F[final_answer = content]
    D -- yes --> E[dispatch each tool - 5s timeout]
    E --> G[append results to messages]
    G --> H{iterations < 10?}
    H -- yes --> C
    H -- no --> I[final_answer = 'Max iterations reached']
    F --> Z[save COMPLETED, push short-term turn, publish done]
    I --> Z
```

## Context assembly (step 1)

The `messages` list is built in this order:

1. `system` — the session's `system_prompt` (the agent's persona).
2. `system` — *"Relevant things you remember about this user"* + the top-3
   pgvector matches for the user message (only if any exist).
3. the last **10** turns from Redis short-term memory (chronological).
4. `user` — the new message.

This gives the model persona + long-term recall + recent conversation + task.

## Stop conditions

- **Natural stop:** the LLM returns text content and **no** `tool_calls`.
- **Safety cap:** 10 iterations (`MAX_ITERATIONS`). On hit, `final_answer` is
  `"Max iterations reached"` and the run still completes cleanly.

There is no unbounded path — verified by
`test_agent_runner.py::test_max_iterations_cap`.

## Hallucinated tool names

The model can only be *offered* the session's enabled tools, but nothing stops
it from inventing a name. The dispatcher (`tools.dispatch`) looks the name up,
finds nothing, and returns:

```
Error: unknown tool 'get_stock_price'. Available tools: ['calculator', ...]
```

That string becomes the tool result fed back to the model, which then adapts.
The loop never raises. Covered by `test_hallucinated_tool_is_recovered`.

## Every step is durable *and* live

For each action the loop calls `_emit_step`, which does two things atomically
from the client's perspective:

1. `INSERT` a `RunStep` (append-only trace, replayable via `GET /runs/{id}/steps`).
2. `PUBLISH` `{"step_type": ..., "payload": {...}}` to Redis `run:{run_id}`
   (relayed live by the SSE endpoint).

Step types: `status`, `llm_call`, `tool_call`, `tool_result`, `tool_timeout`,
`final_answer`, `error`, and the terminal `done`.

## Idempotency & concurrency

`run_agent` first checks whether the run is already terminal (re-delivery →
no-op), then performs an **atomic claim**:

```sql
UPDATE agent_runs SET status='running' WHERE id=:id AND status='queued'
```

If 0 rows are updated, another worker already claimed it and this delivery
bails. This makes duplicate broker deliveries and two-worker races safe without
a distributed lock. Covered by `test_idempotent_rerun_does_not_duplicate`.

## Cancellation (bonus)

`DELETE /runs/{id}` sets a Redis `cancel:{run_id}` flag and calls
`celery_app.control.revoke(task_id, terminate=True, signal="SIGUSR1")`. The loop
polls the flag **between iterations and before each tool call** for a
cooperative stop; the revoke is the hard stop for a task already mid-flight.
The run ends as `CANCELLED` with a `done` event.

## Tokens

`tokens_used` accumulates `response.usage.total_tokens` across every LLM call
(including nested `summarise_text` calls) and is surfaced on
`GET /runs/{id}/status`.
