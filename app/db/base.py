"""Async SQLAlchemy engine, session factories, and the declarative Base.

Two engines are provided:

* ``engine`` / ``AsyncSessionLocal`` — used by the FastAPI process. Requests
  are short-lived and share a normal connection pool.

* ``worker_engine`` / ``WorkerSessionLocal`` — used by the Celery worker.
  The agent loop runs inside ``asyncio.run(...)`` **per task**, which spins up
  a fresh event loop each time. asyncpg connections are bound to the loop that
  created them, so reusing pooled connections across loops raises
  "got Future attached to a different loop". Using ``NullPool`` opens and
  closes a connection per task, sidestepping the problem entirely.
"""
from __future__ import annotations

from sqlalchemy.ext.asyncio import (
    AsyncAttrs,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.pool import NullPool

from app.core.config import settings


class Base(AsyncAttrs, DeclarativeBase):
    """Declarative base for every ORM model."""


# ── FastAPI (pooled) ──
engine = create_async_engine(
    settings.database_url,
    pool_pre_ping=True,
    future=True,
)
AsyncSessionLocal = async_sessionmaker(
    engine, expire_on_commit=False, autoflush=False
)


# ── Celery worker (NullPool — one connection per task loop) ──
worker_engine = create_async_engine(
    settings.database_url,
    poolclass=NullPool,
    future=True,
)
WorkerSessionLocal = async_sessionmaker(
    worker_engine, expire_on_commit=False, autoflush=False
)
