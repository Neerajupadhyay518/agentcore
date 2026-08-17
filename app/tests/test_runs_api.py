"""Integration tests for the HTTP API: auth, sessions, runs, isolation, limits."""
from __future__ import annotations

from app.agent.planner import MockProvider
from app.agent.runner import run_agent
from app.models.agent import RunStatus
from app.tests.conftest import TestSessionLocal


async def test_register_returns_token(client):
    resp = await client.post(
        "/auth/register", json={"email": "new@x.com", "password": "pw1234"}
    )
    assert resp.status_code == 201
    assert resp.json()["access_token"]


async def test_register_duplicate_email_conflicts(client):
    await client.post("/auth/register", json={"email": "dup@x.com", "password": "pw1234"})
    resp = await client.post(
        "/auth/register", json={"email": "dup@x.com", "password": "pw1234"}
    )
    assert resp.status_code == 409
    assert resp.json()["error"]["code"] == "conflict"


async def test_protected_route_requires_auth(client):
    assert (await client.get("/sessions")).status_code == 401


async def test_create_session_rejects_unknown_tool(auth_client):
    resp = await auth_client.post(
        "/sessions",
        json={"name": "S", "tools_enabled": ["web_search", "not_a_tool"]},
    )
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "validation_error"


async def test_create_and_list_session(auth_client):
    resp = await auth_client.post(
        "/sessions",
        json={
            "name": "Research Assistant",
            "system_prompt": "be helpful",
            "tools_enabled": ["web_search", "calculator", "remember_fact"],
        },
    )
    assert resp.status_code == 201
    listed = await auth_client.get("/sessions")
    assert len(listed.json()) == 1


async def test_session_isolation_between_users(auth_client, client):
    # ada (auth_client) creates a session.
    sid = (await auth_client.post("/sessions", json={"name": "A"})).json()["id"]

    # bob registers and tries to read it.
    bob = (await client.post("/auth/register", json={"email": "bob@x.com", "password": "pw1234"})).json()
    auth_client.headers["Authorization"] = f"Bearer {bob['access_token']}"
    resp = await auth_client.get(f"/sessions/{sid}")
    assert resp.status_code == 404  # bob can't see ada's session


async def test_run_lifecycle(auth_client, fake_redis):
    sid = (await auth_client.post(
        "/sessions",
        json={"name": "S", "tools_enabled": ["web_search", "calculator", "remember_fact"]},
    )).json()["id"]

    # Enqueue (Celery is faked → run stays QUEUED and returns instantly).
    run = (await auth_client.post(
        f"/sessions/{sid}/run",
        json={"message": "What is 15% of the population of Dubai, and remember that?"},
    ))
    assert run.status_code == 202
    run_id = run.json()["run_id"]
    assert run.json()["status"] == RunStatus.QUEUED.value

    # Execute the loop directly (what the worker would do).
    await run_agent(run_id, session_maker=TestSessionLocal, redis=fake_redis, provider=MockProvider())

    status = (await auth_client.get(f"/runs/{run_id}/status")).json()
    assert status["status"] == RunStatus.COMPLETED.value
    assert status["step_count"] > 0

    steps = (await auth_client.get(f"/runs/{run_id}/steps")).json()
    assert any(s["step_type"] == "final_answer" for s in steps)


async def test_run_rate_limit_returns_429(auth_client, monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "max_active_runs", 3)
    sid = (await auth_client.post("/sessions", json={"name": "S"})).json()["id"]

    for _ in range(3):
        r = await auth_client.post(f"/sessions/{sid}/run", json={"message": "hi"})
        assert r.status_code == 202

    blocked = await auth_client.post(f"/sessions/{sid}/run", json={"message": "hi"})
    assert blocked.status_code == 429
    assert blocked.json()["error"]["code"] == "rate_limited"


async def test_cancel_run(auth_client):
    sid = (await auth_client.post("/sessions", json={"name": "S"})).json()["id"]
    run_id = (await auth_client.post(f"/sessions/{sid}/run", json={"message": "hi"})).json()["run_id"]

    resp = await auth_client.delete(f"/runs/{run_id}")
    assert resp.status_code == 202
    assert resp.json()["status"] == RunStatus.CANCELLED.value

    # Cancelling an already-terminal run is a conflict.
    again = await auth_client.delete(f"/runs/{run_id}")
    assert again.status_code == 409


async def test_stream_of_completed_run(auth_client, fake_redis):
    sid = (await auth_client.post(
        "/sessions", json={"name": "S", "tools_enabled": ["calculator"]}
    )).json()["id"]
    run_id = (await auth_client.post(
        f"/sessions/{sid}/run", json={"message": "calculate 2 + 2"}
    )).json()["run_id"]
    await run_agent(run_id, session_maker=TestSessionLocal, redis=fake_redis, provider=MockProvider())

    # For a finished run the SSE handler replays history and emits 'done'.
    resp = await auth_client.get(f"/runs/{run_id}/stream")
    assert resp.status_code == 200
    body = resp.text
    assert "data:" in body
    assert '"step_type": "done"' in body
