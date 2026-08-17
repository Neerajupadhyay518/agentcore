"""Structured JSON logging via structlog.

``configure_logging`` is called once at process start (API and worker).
``bind_context`` attaches request/run identifiers to *all* subsequent log
records on the current async task / thread via contextvars, giving full
traceability across the agent loop.
"""
from __future__ import annotations

import logging
import sys

import structlog


def configure_logging() -> None:
    logging.basicConfig(format="%(message)s", stream=sys.stdout, level=logging.INFO)
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def bind_context(**kwargs: object) -> None:
    """Bind key/values (user_id, session_id, run_id, step_type) to log context."""
    clean = {k: v for k, v in kwargs.items() if v is not None}
    structlog.contextvars.bind_contextvars(**clean)


def clear_context() -> None:
    structlog.contextvars.clear_contextvars()


def get_logger(name: str = "agentcore") -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name)
