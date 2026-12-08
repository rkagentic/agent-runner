"""Crash-resume: kill real worker processes mid-run and check the run still completes, with
every tool call that had completed before the crash executed exactly once.

Each test starts its own worker so the recovery path under test is the only one available:

* ``test_redelivery_after_the_pool_process_is_killed``: no beat (no reaper). Recovery must come
  from ``acks_late`` + ``task_reject_on_worker_lost`` requeueing the in-flight message.
* ``test_reaper_recovers_runs_after_the_whole_worker_is_killed``: the main process dies too, so
  nothing requeues the message until Redis' visibility timeout. A fresh worker with beat must
  pick the run up through the reaper (expired lease) well before that.
"""

from __future__ import annotations

import json
import os
import signal
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from agent_runner import services
from agent_runner.config import get_settings
from agent_runner.db import get_session_factory
from agent_runner.events import NullPublisher
from agent_runner.models import RunStatus, StepKind
from agent_runner.tasks import enqueue_run
from tests.helpers import load_run, new_run, ticket_count, tool_calls, unique_goal, wait_for
from tests.helpers import wait_for_status as _wait_for_status
from tests.integration.worker_support import (
    WorkerProcess,
    executing_pid,
    kill_worker_group,
    model_attempts,
    script_store,
    start_worker,
    stop_worker,
)

pytestmark = [pytest.mark.worker, pytest.mark.usefixtures("database")]

TERMINAL = {"succeeded", "failed", "cancelled"}


@pytest.fixture
def workers(tmp_path: Path) -> Iterator[list[WorkerProcess]]:
    started: list[WorkerProcess] = []
    yield started
    for worker in started:
        stop_worker(worker)


def wait_for_status(workers: list[WorkerProcess], run_id: Any, statuses: set[str]) -> Any:
    try:
        return _wait_for_status(run_id, statuses, timeout=60)
    except AssertionError as exc:
        run, _ = load_run(run_id)
        logs = "\n\n".join(worker.log_tail() for worker in workers)
        raise AssertionError(
            f"run stuck in {run.status} ({run.error_code}); logs:\n{logs}"
        ) from exc


def test_redelivery_after_the_pool_process_is_killed(
    workers: list[WorkerProcess], tmp_path: Path
) -> None:
    worker = start_worker(tmp_path, beat=False)
    workers.append(worker)
    goal = unique_goal("crash me")
    final_turn = {"content": [{"type": "text", "text": "There are 60 customers."}]}
    script: list[dict[str, Any]] = [
        {"content": [{"type": "tool_use", "name": "describe_schema", "input": {}}]},
        {
            "content": [
                {
                    "type": "tool_use",
                    "name": "create_ticket",
                    "input": {"title": "Check customer count", "body": "Verify the total."},
                }
            ]
        },
        {
            "content": [
                {
                    "type": "thinking",
                    "thinking": "Count them.",
                    "signature": "fake-signature-2",
                },
                {
                    "type": "tool_use",
                    "name": "sql_query",
                    "input": {"sql": "SELECT count(*) AS n FROM customers"},
                },
            ]
        },
        {**final_turn, "delay_seconds": 120},  # the worker is killed during this call
    ]
    script_store().register(goal, script)

    run = new_run(goal, ["create_ticket", "describe_schema", "sql_query"], enqueue=enqueue_run)
    paused = wait_for_status(workers, run.id, {"awaiting_approval", *TERMINAL})
    assert paused.status == RunStatus.AWAITING_APPROVAL
    services.decide(
        get_session_factory(),
        NullPublisher(),
        run.id,
        approve=True,
        reason=None,
        enqueue=enqueue_run,
    )

    # All three tools have completed and the final model call is in flight.
    wait_for(lambda: model_attempts(run.id, 3) >= 1, timeout=45)
    before, steps_before = load_run(run.id)
    assert [call.attempts for call in tool_calls(steps_before)] == [1, 1, 1]
    assert ticket_count(run.id) == 1

    os.kill(executing_pid(run.id, worker), signal.SIGKILL)
    # The replacement process gets a prompt answer for the same turn.
    script_store().register(goal, [*script[:3], final_turn])

    final = wait_for_status(workers, run.id, TERMINAL)
    assert final.status == RunStatus.SUCCEEDED, final.error_message
    assert final.final_output == "There are 60 customers."
    _, steps = load_run(run.id)
    calls = tool_calls(steps)
    assert [call.tool_name for call in calls] == ["describe_schema", "create_ticket", "sql_query"]
    assert [call.attempts for call in calls] == [1, 1, 1]  # nothing ran twice
    assert all(not call.is_error for call in calls)
    assert ticket_count(run.id) == 1
    assert json.loads(calls[2].result_content or "{}")["rows"] == [[60]]
    assert len([s for s in steps if s.kind == StepKind.MODEL_TURN]) == 4
    # The final turn was requested twice, and the replayed transcript (thinking block and
    # signature included) passed the fake's byte-for-byte prefix check.
    assert model_attempts(run.id, 3) == 2
    # Initial run, resume after approval, resume after the crash; no reaper involved.
    assert final.executions == before.executions + 1 == 3
    assert final.recoveries == 0
    assert "WorkerLostError" in worker.log()


def test_reaper_recovers_runs_after_the_whole_worker_is_killed(
    workers: list[WorkerProcess], tmp_path: Path
) -> None:
    first = start_worker(tmp_path, beat=True)
    workers.append(first)
    goal = unique_goal("kill everything")
    final_turn = {"content": [{"type": "text", "text": "done after a full crash"}]}
    script: list[dict[str, Any]] = [
        {"content": [{"type": "tool_use", "name": "describe_schema", "input": {}}]},
        {**final_turn, "delay_seconds": 120},
    ]
    script_store().register(goal, script)
    run = new_run(goal, ["describe_schema"], enqueue=enqueue_run)

    wait_for(lambda: model_attempts(run.id, 1) >= 1, timeout=45)
    executing_pid(run.id, first)  # the run is leased by this worker
    kill_worker_group(first)
    script_store().register(goal, [script[0], final_turn])

    crashed, _ = load_run(run.id)
    assert crashed.status == RunStatus.RUNNING
    started = time.monotonic()
    workers.append(start_worker(tmp_path, beat=True))
    final = wait_for_status(workers, run.id, TERMINAL)
    elapsed = time.monotonic() - started

    assert final.status == RunStatus.SUCCEEDED, final.error_message
    assert final.recoveries >= 1  # the reaper re-enqueued it
    # Well inside the 60 s visibility timeout used in tests: the reaper, not Redis, recovered it.
    assert elapsed < get_settings().celery_visibility_timeout_seconds
    calls = tool_calls(load_run(run.id)[1])
    assert [call.attempts for call in calls] == [1]
    assert model_attempts(run.id, 1) == 2
