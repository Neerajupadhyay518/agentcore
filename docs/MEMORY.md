# Memory & State

Source: [`app/agent/memory_manager.py`](../app/agent/memory_manager.py),
[`app/models/memory.py`](../app/models/memory.py).

## Two tiers

| | Short-term | Long-term |
|-|------------|-----------|
| Store | Redis list | Postgres + pgvector |
| Scope | per **session** | per **user** |
| Key/Table | `stm:{session_id}` | `long_term_memory` |
| Written | after every completed run | when `remember_fact` runs |
| Read | last 10 turns at loop start | top-3 semantic matches at loop start |
| Eviction | `LTRIM` to last 20 turns | manual (`DELETE /memory/{id}`) |

## Short-term (context window management)

```python
LPUSH stm:{session_id}  {"user": ..., "assistant": ...}
LTRIM stm:{session_id}  0 19        # keep only the last 20 turns
```

At loop start we `LRANGE 0 9`, reverse (LPUSH stores newest-first), and expand
each turn into `user`+`assistant` messages. The window is **bounded**, so
context never grows without limit and survives process restarts (unlike an
in-process buffer). Covered by `test_memory.py::test_short_term_window_and_trim`.

## Long-term (semantic recall)

`remember_fact` embeds a fact with `text-embedding-3-small` (1536-dim) and
inserts it. Retrieval:

```sql
SELECT *, embedding <=> :query_vec AS distance
FROM long_term_memory
WHERE user_id = :uid          -- isolation + candidate pruning
ORDER BY embedding <=> :query_vec
LIMIT 3;
```

`<=>` is pgvector's cosine distance. The `user_id` filter is the isolation
boundary and also prunes the candidate set before the ANN search. Covered by
`test_long_term_add_and_search` and `test_long_term_user_isolation`.

## Indexing — the "500 memories" review question

**Q: with 500 long-term entries, what's the query cost, and what index?**

- **No index** → a sequential scan: 500 exact 1536-dim distance computations per
  query. Fine at 500, but O(N) — it degrades linearly and will hurt at 10⁵–10⁶.
- **This project uses an HNSW index** (`vector_cosine_ops`, migration `0001`):

  ```sql
  CREATE INDEX ix_long_term_memory_embedding
  ON long_term_memory USING hnsw (embedding vector_cosine_ops);
  ```

  HNSW gives ~**O(log N)** approximate-nearest-neighbour lookups with high
  recall, so latency stays flat as memory grows. IVFFlat is the alternative
  (needs a `lists` parameter and training data, better for very large,
  static sets); HNSW is the better default for an incrementally-growing,
  moderate-size per-user store.
- The `user_id` btree index prunes to one user's rows first, so each user's
  effective search space is small regardless of global table size.

At exactly 500 rows the planner may still pick a seq scan (it can be cheaper
than the index for tiny sets) — that's correct behaviour; the index earns its
keep as N grows.

## Isolation & concurrency — the review questions

- **Two users submit at once — shared resources?** The Celery broker (Redis)
  and both datastores are shared infra, but there is **no shared mutable
  application state**: every run gets its own DB session and its own event loop
  (`asyncio.run` per task, `NullPool`). The rate-limit counter and short-term
  list are namespaced by `user_id`/`session_id`.
- **How is isolation enforced at the query level?** Every query filters by the
  authenticated `user_id` (sessions directly; runs/steps via a join to
  `agent_sessions`; memory directly). Cross-user access returns **404**, never
  another user's data. There is no endpoint that reads across users.
