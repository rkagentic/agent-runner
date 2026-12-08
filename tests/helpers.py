"""Shared test helpers."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from typing import Any

from sqlalchemy import func, select

from agent_runner.config import get_settings
from agent_runner.db import get_session_factory, session_scope
from agent_runner.models import Run, Step, StepKind, Ticket
from agent_runner.schemas import RunCreate, RunView
from agent_runner.services import create_run


class RecordingPublisher:
    def __init__(self) -> None:
        self.events: list[tuple[uuid.UUID, dict[str, Any]]] = []

    def publish(self, run_id: uuid.UUID, event: dict[str, Any]) -> None:
        self.events.append((run_id, event))

    def types(self) -> list[str]:
        return [str(event["type"]) for _, event in self.events]


class RecordingEnqueue:
    def __init__(self) -> None:
        self.calls: list[uuid.UUID] = []

    def __call__(self, run_id: uuid.UUID) -> None:
        self.calls.append(run_id)


def new_run(
    goal: str,
    tools: list[str],
    *,
    max_steps: int | None = None,
    timeout_seconds: int | None = None,
    enqueue: Callable[[uuid.UUID], None] | None = None,
) -> RunView:
    payload = RunCreate(
        goal=goal, tools=tools, max_steps=max_steps, timeout_seconds=timeout_seconds
    )
    return create_run(get_session_factory(), get_settings(), payload, enqueue or RecordingEnqueue())


def unique_goal(label: str) -> str:
    return f"{label} [{uuid.uuid4().hex[:8]}]"


def load_run(run_id: uuid.UUID) -> tuple[Run, list[Step]]:
    with session_scope() as session:
        run = session.get_one(Run, run_id)
        steps = sorted(run.steps, key=lambda step: step.seq)
        return run, steps


def tool_calls(steps: list[Step]) -> list[Step]:
    return [step for step in steps if step.kind == StepKind.TOOL_CALL]


def ticket_count(run_id: uuid.UUID) -> int:
    with session_scope() as session:
        return int(
            session.execute(
                select(func.count()).select_from(Ticket).where(Ticket.run_id == run_id)
            ).scalar_one()
        )


def wait_for(
    predicate: Callable[[], bool], *, timeout: float = 30.0, interval: float = 0.1
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(interval)
    raise AssertionError(f"condition not met within {timeout} s")


def wait_for_status(run_id: uuid.UUID, statuses: set[str], *, timeout: float = 30.0) -> Run:
    def done() -> bool:
        run, _ = load_run(run_id)
        return run.status in statuses

    wait_for(done, timeout=timeout)
    return load_run(run_id)[0]
