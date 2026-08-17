"""End-to-end demo of AgentCore mirroring the case-study scenario.

Runs against a live API (default http://localhost:8000). With the stack in
mock mode it needs no OpenAI key.

    python scripts/demo.py

Flow: register -> create "Research Assistant" -> submit the Dubai task ->
stream steps live -> print the persisted trace -> search long-term memory.
"""
from __future__ import annotations

import json
import sys
import time

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
EMAIL = f"demo-{int(time.time())}@example.com"


def main() -> None:
    with httpx.Client(base_url=BASE, timeout=30) as c:
        token = c.post(
            "/auth/register", json={"email": EMAIL, "password": "s3cr3t-pw"}
        ).json()["access_token"]
        c.headers["Authorization"] = f"Bearer {token}"
        print(f"[ok] registered {EMAIL}")

        session = c.post(
            "/sessions",
            json={
                "name": "Research Assistant",
                "system_prompt": "You are a meticulous research assistant.",
                "tools_enabled": ["web_search", "calculator", "remember_fact"],
            },
        ).json()
        print(f"[ok] created session {session['id']}")

        run = c.post(
            f"/sessions/{session['id']}/run",
            json={
                "message": "What is 15% of the current population of Dubai, "
                "and remember that fact for me?"
            },
        ).json()
        run_id = run["run_id"]
        print(f"[ok] enqueued run {run_id} (status={run['status']})")

        # Stream steps live via SSE.
        print("\n-- live SSE stream -----------------------------")
        with c.stream("GET", f"/runs/{run_id}/stream") as s:
            for line in s.iter_lines():
                if line.startswith("data:"):
                    evt = json.loads(line[5:].strip())
                    if evt.get("step_type") == "done":
                        print(f"  - done (status={evt.get('status')})")
                        break
                    print(f"  - {evt.get('step_type')}: {json.dumps(evt.get('payload'))[:100]}")

        # Poll final status.
        status = c.get(f"/runs/{run_id}/status").json()
        print(f"\n[ok] final status: {status['status']} | tokens={status['tokens_used']} "
              f"| steps={status['step_count']}")
        print(f"  final answer: {status['final_answer']}")

        # Inspect long-term memory.
        hits = c.get("/memory/search", params={"q": "Dubai population"}).json()
        print(f"\n[ok] memory search 'Dubai population' -> {len(hits)} hit(s)")
        for h in hits:
            print(f"  - [{h['score']}] {h['content'][:80]}")


if __name__ == "__main__":
    main()
