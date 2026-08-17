"""Celery application factory.

Redis is both broker and result backend. ``task_acks_late`` means a task is
acknowledged only after it finishes, so a worker crash re-delivers the message
— safe because ``execute_agent_run`` is idempotent (see runner claim logic).
"""
from __future__ import annotations

from celery import Celery

from app.core.config import settings
from app.core.logging import configure_logging

configure_logging()

celery_app = Celery(
    "agentcore",
    broker=settings.redis_url,
    backend=settings.redis_url,
    include=["app.tasks.agent_tasks"],
)

celery_app.conf.update(
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    task_track_started=True,
    result_expires=3600,
    timezone="UTC",
    broker_connection_retry_on_startup=True,
)
