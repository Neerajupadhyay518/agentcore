"""Test fixtures: hermetic Postgres+pgvector DB, fake Redis, mock LLM, client.

Design:
* The **LLM is always mocked** — no test ever hits OpenAI (``LLM_PROVIDER=mock``
  is forced before the app imports).
* **Redis is faked** in-memory via ``fakeredis`` (no external server needed).
* A dedicated **Postgres test database** is auto-created (pgvector + tables) so
  the real vector/array/JSONB/enum columns are exercised. Requires a running
  Postgres server (the docker-compose ``postgres`` service, or a local one).
* Celery is **not** invoked; ``execute_agent_run.delay`` is patched to a no-op,
  and loop behaviour is tested by awaiting ``run_agent`` directly.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("LLM_PROVIDER", "mock")

import fakeredis.aioredis as fake_aioredis  # noqa: E402
import pytest  # noqa: E402
import pytest_asyncio  # noqa: E402
from httpx import ASGITransport, AsyncClient  # noqa: E402
from sqlalchemy import create_engine, text  # noqa: E402
from sqlalchemy.ext.asyncio import (  # noqa: E402
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool  # noqa: E402

from app.core.config import settings  # noqa: E402
from app.db.base import Base  # noqa: E402
import app.models  # noqa: F401,E402  -- register models on Base.metadata

# ── Test database URLs (derive "<db>_test" from the configured DB) ──
_TEST_DB = "agentcore_test"


def _swap_db(url: str, db: str) -> str:
    base, _, _old = url.rpartition("/")
    return f"{base}/{db}"


ASYNC_TEST_URL = _swap_db(settings.database_url, _TEST_DB)
SYNC_TEST_URL = _swap_db(settings.sync_database_url, _TEST_DB)
SYNC_ADMIN_URL = _swap_db(settings.sync_database_url, "postgres")


def _ensure_test_database() -> None:
    """Create the test database + pgvector extension if they don't exist."""
    admin = create_engine(SYNC_ADMIN_URL, isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        exists = conn.execute(
            text("SELECT 1 FROM pg_database WHERE datname = :n"), {"n": _TEST_DB}
        ).scalar()
        if not exists:
            conn.execute(text(f'CREATE DATABASE "{_TEST_DB}"'))
    admin.dispose()

    sync = create_engine(SYNC_TEST_URL)
    with sync.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    sync.dispose()


# ── Async engine used by the app + runner during tests ──
async_engine = create_async_engine(ASYNC_TEST_URL, poolclass=NullPool)
TestSessionLocal = async_sessionmaker(async_engine, expire_on_commit=False)


@pytest.fixture(scope="session", autouse=True)
def _schema():
    """Create the schema once for the whole test session."""
    _ensure_test_database()
    sync = create_engine(SYNC_TEST_URL)
    Base.metadata.drop_all(sync)
    Base.metadata.create_all(sync)
    yield
    Base.metadata.drop_all(sync)
    sync.dispose()


@pytest.fixture(autouse=True)
def _clean_tables(_schema):
    """Truncate all tables before each test for isolation."""
    sync = create_engine(SYNC_TEST_URL)
    tables = ", ".join(t.name for t in reversed(Base.metadata.sorted_tables))
    with sync.begin() as conn:
        conn.execute(text(f"TRUNCATE {tables} RESTART IDENTITY CASCADE"))
    sync.dispose()
    yield


@pytest_asyncio.fixture
async def db():
    async with TestSessionLocal() as session:
        yield session


@pytest.fixture
def fake_redis():
    return fake_aioredis.FakeRedis(decode_responses=True)


@pytest.fixture
def provider():
    from app.agent.planner import MockProvider

    return MockProvider()


@pytest_asyncio.fixture
async def client(fake_redis):
    """httpx client bound to the app, with DB + Redis + Celery overridden."""
    from app.core.dependencies import get_db, get_redis
    from app.main import app
    import app.routers.runs as runs_module

    async def _get_db():
        async with TestSessionLocal() as session:
            yield session

    async def _get_redis():
        return fake_redis

    app.dependency_overrides[get_db] = _get_db
    app.dependency_overrides[get_redis] = _get_redis

    # Never touch a real Celery broker in tests.
    fake_task = SimpleNamespace(delay=lambda run_id: SimpleNamespace(id="task-test"))
    original_task = runs_module.execute_agent_run
    runs_module.execute_agent_run = fake_task
    original_revoke = runs_module.celery_app.control.revoke
    runs_module.celery_app.control.revoke = lambda *a, **k: None

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c

    runs_module.execute_agent_run = original_task
    runs_module.celery_app.control.revoke = original_revoke
    app.dependency_overrides.clear()


@pytest_asyncio.fixture
async def auth_client(client):
    """A client already registered + authenticated (Bearer header set)."""
    resp = await client.post(
        "/auth/register",
        json={"email": "ada@example.com", "password": "s3cr3t-pw"},
    )
    token = resp.json()["access_token"]
    client.headers["Authorization"] = f"Bearer {token}"
    return client
