"""FastAPI application factory.

Wires the lifespan (logging + clean engine disposal), a request-id logging
middleware for traceability, the consistent error envelope, and every router.
"""
from __future__ import annotations

import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from app import __version__
from app.core.config import settings
from app.core.errors import register_exception_handlers
from app.core.logging import bind_context, clear_context, configure_logging, get_logger
from app.db.base import engine
from app.routers import auth, memory, runs, sessions, stream

log = get_logger("agentcore.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    log.info("startup", llm_provider=settings.llm_provider, version=__version__)
    yield
    await engine.dispose()
    log.info("shutdown")


def create_app() -> FastAPI:
    app = FastAPI(
        title="AgentCore",
        version=__version__,
        summary="Backend API for ReAct-style AI agent sessions.",
        description=(
            "Create agent sessions, submit tasks in plain English, and watch "
            "the agent think step-by-step. Runs, steps, and long-term memory "
            "are persisted; each step streams live over SSE."
        ),
        lifespan=lifespan,
    )

    register_exception_handlers(app)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
        bind_context(request_id=request_id, path=request.url.path)
        try:
            response = await call_next(request)
        finally:
            clear_context()
        response.headers["x-request-id"] = request_id
        return response

    @app.get("/health", tags=["meta"], summary="Liveness probe")
    async def health() -> dict[str, str]:
        return {"status": "ok", "llm_provider": settings.llm_provider}

    for r in (auth.router, sessions.router, runs.router, stream.router, memory.router):
        app.include_router(r)

    return app


app = create_app()
