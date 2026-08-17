"""Memory tests: Redis short-term window + pgvector long-term retrieval."""
from __future__ import annotations

from app.agent.memory_manager import MemoryManager
from app.agent.planner import MockProvider
from app.models.user import User
from app.tests.conftest import TestSessionLocal


async def _make_user(email: str) -> str:
    async with TestSessionLocal() as db:
        user = User(email=email, hashed_password="x")
        db.add(user)
        await db.commit()
        return user.id


# ── Short-term (Redis) ──
async def test_short_term_window_and_trim(fake_redis):
    mgr = MemoryManager(session=None, redis=fake_redis, provider=MockProvider())
    for i in range(25):
        await mgr.push_turn("sess-1", f"q{i}", f"a{i}")

    recent = await mgr.get_recent("sess-1", n=10)
    # 10 turns → 20 messages (user + assistant), chronological, newest last.
    assert len(recent) == 20
    assert recent[-2] == {"role": "user", "content": "q24"}

    # LTRIM keeps only the last 20 turns overall.
    all_turns = await mgr.get_recent("sess-1", n=100)
    assert len(all_turns) == 40


# ── Long-term (pgvector) ──
async def test_long_term_add_and_search(db, fake_redis):
    user_id = await _make_user("mem@x.com")
    mgr = MemoryManager(session=db, redis=fake_redis, provider=MockProvider())

    await mgr.add_memory(user_id, "The user's name is Ada Lovelace.")
    await mgr.add_memory(user_id, "The user prefers metric units.")

    # Exact-content query → identical embedding → distance 0 → ranks first.
    hits = await mgr.search(user_id, "The user's name is Ada Lovelace.", k=5)
    assert hits
    assert hits[0].memory.content == "The user's name is Ada Lovelace."
    assert hits[0].score > 0.99


async def test_long_term_user_isolation(db, fake_redis):
    a = await _make_user("a@x.com")
    b = await _make_user("b@x.com")
    mgr = MemoryManager(session=db, redis=fake_redis, provider=MockProvider())

    await mgr.add_memory(a, "secret belonging to A")
    await mgr.add_memory(b, "secret belonging to B")

    hits = await mgr.search(a, "secret", k=5)
    assert all(h.memory.user_id == a for h in hits)
    assert all("B" not in h.memory.content for h in hits)


# ── API surface ──
async def test_memory_endpoints(auth_client, fake_redis):
    # Seed a memory via a completed run that calls remember_fact.
    from app.agent.runner import run_agent

    sid = (await auth_client.post(
        "/sessions", json={"name": "S", "tools_enabled": ["remember_fact"]}
    )).json()["id"]
    run_id = (await auth_client.post(
        f"/sessions/{sid}/run",
        json={"message": "Please remember that my favourite colour is teal."},
    )).json()["run_id"]
    await run_agent(run_id, session_maker=TestSessionLocal, redis=fake_redis, provider=MockProvider())

    listing = await auth_client.get("/memory")
    assert listing.status_code == 200
    assert len(listing.json()) == 1

    search = await auth_client.get("/memory/search", params={"q": "favourite colour"})
    assert search.status_code == 200
    assert len(search.json()) >= 1
