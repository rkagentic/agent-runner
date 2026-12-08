"""Celery tasks: drive a run, and the periodic reaper."""

from __future__ import annotations

import logging
import os
import random
import socket
import uuid
from typing import Any

from celery import Task

from agent_runner.celery_app import celery_app
from agent_runner.config import get_settings
from agent_runner.db import get_session_factory
from agent_runner.events import RedisEventPublisher
from agent_runner.runtime import get_executor, get_redis
from agent_runner.services import reap_stuck_runs as reap

log = logging.getLogger(__name__)


def enqueue_run(run_id: uuid.UUID) -> None:
    run_agent.apply_async(args=(str(run_id),), queue=get_settings().celery_queue)


@celery_app.task(
    name="agent_runner.run_agent",
    bind=True,
    acks_late=True,
    reject_on_worker_lost=True,
    max_retries=None,
    ignore_result=True,
)
def run_agent(self: Task[Any, Any], run_id: str) -> str:
    """Drive one run until it finishes, pauses for approval, or needs a delayed retry.

    Safe to deliver more than once: the run lease admits one executor at a time and every
    completed step is skipped on resume.
    """
    owner = f"{socket.gethostname()}:{os.getpid()}:{self.request.id}:{uuid.uuid4().hex[:8]}"
    outcome = get_executor().execute(uuid.UUID(run_id), owner)
    log.info("run %s: %s (%s)", run_id, outcome.kind, outcome.status)
    if outcome.kind == "retry" and outcome.delay_seconds is not None:
        raise self.retry(countdown=outcome.delay_seconds)
    if outcome.kind == "leased_elsewhere" and outcome.delay_seconds is not None:
        # Typically a redelivery after a worker died: wait for the dead worker's lease to run
        # out, then take over. If the holder is alive, the next attempt sees a finished run.
        raise self.retry(countdown=outcome.delay_seconds + random.uniform(0.2, 1.0))  # noqa: S311
    return outcome.kind


@celery_app.task(name="agent_runner.reap_stuck_runs", ignore_result=True)
def reap_stuck_runs() -> dict[str, Any]:
    settings = get_settings()
    report = reap(
        get_session_factory(),
        settings,
        RedisEventPublisher(get_redis()),
        enqueue_run,
        max_recoveries=settings.max_recoveries,
    )
    return report.as_dict()
