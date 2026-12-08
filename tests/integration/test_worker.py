"""End to end through a real Celery worker (prefork, with embedded beat), PostgreSQL and Redis.

Runs are created and decided through the same service functions the API uses and enqueued
with the real ``enqueue_run``; the worker uses the fake model through Redis-stored scripts.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterator
from typing import Any

import pytest

from agent_runner import services
from agent_runner.db import get_session_factory
from agent_runner.events import NullPublisher
from agent_runner.models import Approval, RunStatus, StepKind
from agent_runner.tasks import enqueue_run
from tests.helpers import load_run, new_run, ticket_count, tool_calls, unique_goal, wait_for
from tests.helpers import wait_for_status as _wait_for_status
from tests.integration.worker_support import (
    WorkerProcess,
    model_attempts,
    script_store,
    start_worker,
    stop_worker,
)

pytestmark = [pytest.mark.worker, pytest.mark.usefixtures("database")]

TERMINAL = {"succeeded", "failed", "cancelled"}
TICKET = {"title": "Restock tents", "body": "Ridgeline stock is low.", "priority": "normal"}


@pytest.fixture(scope="module")
def worker(database: None, tmp_path_factory: pytest.TempPathFactory) -> Iterator[WorkerProcess]:
    process = start_worker(tmp_path_factory.mktemp("worker"), beat=True)
    yield process
    stop_worker(process)


def wait_for_status(worker: WorkerProcess, run_id: Any, statuses: set[str]) -> Any:
    try:
        return _wait_for_status(run_id, statuses, timeout=45)
    except AssertionError as exc:
        run, _ = load_run(run_id)
        raise AssertionError(
            f"run stuck in {run.status} ({run.error_code}); worker log:\n{worker.log_tail()}"
        ) from exc


def scripted(label: str, script: list[dict[str, Any]]) -> str:
    goal = unique_goal(label)
    script_store().register(goal, script)
    return goal


def tool_use(name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
    return {"content": [{"type": "tool_use", "name": name, "input": tool_input}]}


def answer(text: str, **extra: Any) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], **extra}


def test_happy_path(worker: WorkerProcess) -> None:
    run = new_run(
        unique_goal("Top products"), ["describe_schema", "sql_query"], enqueue=enqueue_run
    )
    final = wait_for_status(worker, run.id, TERMINAL)
    assert final.status == RunStatus.SUCCEEDED, final.error_message
    _, steps = load_run(run.id)
    assert [call.tool_name for call in tool_calls(steps)] == ["describe_schema", "sql_query"]
    assert all(not call.is_error and call.attempts == 1 for call in tool_calls(steps))
    assert final.final_output
    assert "[fake model]" in final.final_output
    assert final.executions == 1


def test_transient_errors_are_retried_by_celery(worker: WorkerProcess) -> None:
    goal = scripted("flaky", [answer("recovered", errors=[529, 429, 503])])
    run = new_run(goal, ["describe_schema"], enqueue=enqueue_run)
    final = wait_for_status(worker, run.id, TERMINAL)
    assert final.status == RunStatus.SUCCEEDED, final.error_message
    assert final.model_retries == 3
    assert final.executions == 4  # one task execution per attempt (Celery retry with countdown)
    assert final.final_output == "recovered"


def test_non_retryable_error_fails_the_run(worker: WorkerProcess) -> None:
    goal = scripted("auth", [answer("never", errors=[401])])
    run = new_run(goal, ["describe_schema"], enqueue=enqueue_run)
    final = wait_for_status(worker, run.id, TERMINAL)
    assert final.status == RunStatus.FAILED
    assert final.error_code == "model_error"
    assert final.model_retries == 0


def test_step_budget(worker: WorkerProcess) -> None:
    goal = scripted("loop", [tool_use("describe_schema", {})] * 10)
    run = new_run(goal, ["describe_schema"], max_steps=3, enqueue=enqueue_run)
    final = wait_for_status(worker, run.id, TERMINAL)
    assert final.status == RunStatus.FAILED
    assert final.error_code == "step_budget_exhausted"
    assert final.steps_used == 3


def test_cancellation_reaches_a_running_loop(worker: WorkerProcess) -> None:
    goal = scripted("slow", [tool_use("describe_schema", {}), answer("late", delay_seconds=60)])
    run = new_run(goal, ["describe_schema"], enqueue=enqueue_run)
    wait_for(lambda: model_attempts(run.id, 1) >= 1, timeout=30)  # second model call started

    view = services.cancel_run(get_session_factory(), NullPublisher(), run.id)
    assert view.cancel_requested
    started = time.monotonic()
    final = wait_for_status(worker, run.id, TERMINAL)
    assert final.status == RunStatus.CANCELLED
    assert time.monotonic() - started < 10
    _, steps = load_run(run.id)
    assert [s.kind for s in steps] == [StepKind.MODEL_TURN, StepKind.TOOL_CALL]


@pytest.mark.parametrize("approve", [True, False])
def test_approval_flow(worker: WorkerProcess, approve: bool) -> None:
    goal = scripted("ticket", [tool_use("create_ticket", TICKET), answer("all done")])
    run = new_run(goal, ["create_ticket"], enqueue=enqueue_run)
    paused = wait_for_status(worker, run.id, {"awaiting_approval", *TERMINAL})
    assert paused.status == RunStatus.AWAITING_APPROVAL
    assert ticket_count(run.id) == 0

    services.decide(
        get_session_factory(),
        NullPublisher(),
        run.id,
        approve=approve,
        reason=None if approve else "not this week",
        enqueue=enqueue_run,
    )
    final = wait_for_status(worker, run.id, TERMINAL)
    assert final.status == RunStatus.SUCCEEDED, final.error_message
    call = tool_calls(load_run(run.id)[1])[0]
    if approve:
        assert call.approval == Approval.APPROVED
        assert ticket_count(run.id) == 1
        assert json.loads(call.result_content or "{}")["created"] is True
    else:
        assert call.approval == Approval.REJECTED
        assert ticket_count(run.id) == 0
        assert call.is_error
        assert "not this week" in (call.result_content or "")


def test_messages_for_unknown_runs_are_dropped(worker: WorkerProcess) -> None:
    """A message whose run does not exist is consumed and dropped, not retried forever."""
    missing = uuid.uuid4()
    enqueue_run(missing)
    run = new_run(
        unique_goal("after a bogus message"), ["describe_schema", "sql_query"], enqueue=enqueue_run
    )
    assert wait_for_status(worker, run.id, TERMINAL).status == RunStatus.SUCCEEDED
    assert f"run {missing}: not_found" in worker.log()
