"""Celery application: Redis broker, late acks, one message per worker process at a time."""

from __future__ import annotations

from typing import Any

from celery import Celery
from celery.signals import worker_process_init

from agent_runner.config import get_settings
from agent_runner.db import reset_engines


def create_celery() -> Celery:
    settings = get_settings()
    app = Celery("agent_runner", include=["agent_runner.tasks"])
    app.conf.update(
        broker_url=settings.redis_url,
        broker_connection_retry_on_startup=True,
        # Ack only after the task returns; if the worker process dies mid-task, requeue the
        # message instead of acking it (Celery acks by default when the child is lost).
        task_acks_late=True,
        task_reject_on_worker_lost=True,
        # A worker process holds at most one unacknowledged run message, so a crash strands at
        # most one run per process and other workers keep draining the queue.
        worker_prefetch_multiplier=1,
        # Unacked messages on Redis are redelivered after this many seconds. Runs are also
        # protected by their own lease, so a duplicate delivery is harmless (see README).
        broker_transport_options={
            "visibility_timeout": settings.celery_visibility_timeout_seconds,
        },
        # On broker connection loss, stop tasks that can no longer be acked (Celery 6 default).
        worker_cancel_long_running_tasks_on_connection_loss=True,
        task_default_queue=settings.celery_queue,
        task_ignore_result=True,
        task_serializer="json",
        accept_content=["json"],
        timezone="UTC",
        beat_schedule={
            "reap-stuck-runs": {
                "task": "agent_runner.reap_stuck_runs",
                "schedule": settings.reaper_interval_seconds,
                "options": {
                    "queue": settings.celery_queue,
                    "expires": settings.reaper_interval_seconds,
                },
            }
        },
    )
    return app


celery_app = create_celery()


@worker_process_init.connect
def _reset_after_fork(**_kwargs: Any) -> None:
    """Never share database connections between the parent and forked pool processes."""
    from agent_runner.runtime import reset_runtime

    reset_engines()
    reset_runtime()
