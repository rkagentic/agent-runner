"""Run operations shared by the API and the beat job: create, cancel, decide, reap."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session, selectinload, sessionmaker

from agent_runner.agent.prompts import SYSTEM_PROMPT
from agent_runner.config import Settings
from agent_runner.db import db_now, session_scope
from agent_runner.events import EventPublisher
from agent_runner.llm.fake import FAKE_MODEL_NAME
from agent_runner.models import (
    TERMINAL_STATUSES,
    Approval,
    Run,
    RunStatus,
    Step,
    StepKind,
    ToolCallStatus,
)
from agent_runner.schemas import RunCreate, RunView, run_view, status_event, step_event
from agent_runner.tools import registry
from agent_runner.tools.base import ToolResult

log = logging.getLogger(__name__)

Enqueue = Callable[[uuid.UUID], None]


class RunNotFoundError(LookupError):
    pass


class ConflictError(RuntimeError):
    pass


class InvalidRequestError(ValueError):
    pass


def _enqueue_safely(enqueue: Enqueue, run_id: uuid.UUID) -> None:
    """Enqueue after commit. If the broker is down the run stays queued in the database and the
    reaper enqueues it again once it has been waiting longer than ``QUEUED_STUCK_SECONDS``."""
    try:
        enqueue(run_id)
    except Exception:
        log.exception("could not enqueue run %s; the reaper will retry", run_id)


def _lock_run(session: Session, run_id: uuid.UUID) -> Run:
    run = session.execute(
        select(Run).where(Run.id == run_id).with_for_update()
    ).scalar_one_or_none()
    if run is None:
        raise RunNotFoundError(str(run_id))
    return run


def create_run(
    sessions: sessionmaker[Session],
    settings: Settings,
    payload: RunCreate,
    enqueue: Enqueue,
) -> RunView:
    try:
        definitions = registry.definitions(payload.tools)
    except registry.UnknownToolError as exc:
        raise InvalidRequestError(str(exc)) from exc
    max_steps = payload.max_steps or settings.default_max_steps
    if max_steps > settings.max_steps_limit:
        raise InvalidRequestError(f"max_steps must be at most {settings.max_steps_limit}")
    timeout = payload.timeout_seconds or settings.default_run_timeout_seconds
    if timeout > settings.max_run_timeout_seconds:
        raise InvalidRequestError(
            f"timeout_seconds must be at most {settings.max_run_timeout_seconds}"
        )

    with session_scope(sessions) as session:
        now = db_now(session)
        run = Run(
            goal=payload.goal,
            tools=sorted(set(payload.tools)),
            max_steps=max_steps,
            timeout_seconds=timeout,
            status=RunStatus.QUEUED,
            model_backend=settings.model_backend,
            model=settings.anthropic_model
            if settings.model_backend == "anthropic"
            else FAKE_MODEL_NAME,
            request_config={
                "max_tokens": settings.anthropic_max_tokens,
                "effort": settings.anthropic_effort,
                "thinking_display": settings.anthropic_thinking_display,
                "refusal_fallbacks": settings.anthropic_refusal_fallbacks,
            },
            system_prompt=SYSTEM_PROMPT,
            tool_definitions=definitions,
            deadline_at=now + timedelta(seconds=timeout),
            enqueued_at=now,
            cancel_requested=False,
            steps_used=0,
            executions=0,
            recoveries=0,
            model_retries=0,
            consecutive_model_errors=0,
            input_tokens=0,
            output_tokens=0,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=0,
        )
        session.add(run)
        session.flush()
        session.refresh(run)
        view = run_view(run, [])
    log.info("created run %s (%s, tools=%s)", run.id, run.model, ",".join(run.tools))
    _enqueue_safely(enqueue, run.id)
    return view


def get_run(sessions: sessionmaker[Session], run_id: uuid.UUID) -> RunView:
    with session_scope(sessions) as session:
        run = session.execute(
            select(Run).where(Run.id == run_id).options(selectinload(Run.steps))
        ).scalar_one_or_none()
        if run is None:
            raise RunNotFoundError(str(run_id))
        return run_view(run)


def list_runs(sessions: sessionmaker[Session], *, status: str | None, limit: int) -> list[RunView]:
    with session_scope(sessions) as session:
        query = select(Run).order_by(Run.created_at.desc()).limit(limit)
        if status:
            query = query.where(Run.status == status)
        return [run_view(run, [], include_steps=False) for run in session.scalars(query)]


def cancel_run(
    sessions: sessionmaker[Session], events: EventPublisher, run_id: uuid.UUID
) -> RunView:
    """Request cancellation.

    A run that no worker is executing right now is cancelled immediately. A running one gets
    ``cancel_requested``; its loop notices between steps (or while a model call streams) and
    finishes the run as ``cancelled``.
    """
    with session_scope(sessions) as session:
        run = _lock_run(session, run_id)
        if run.status in TERMINAL_STATUSES:
            raise ConflictError(f"run is already {run.status}")
        now = db_now(session)
        run.cancel_requested = True
        live_lease = run.lease_owner is not None and (
            run.lease_expires_at is not None and run.lease_expires_at > now
        )
        if not live_lease:
            run.status = RunStatus.CANCELLED
            run.finished_at = now
            run.error_code = "cancelled"
            run.error_message = "cancelled on request"
            run.lease_owner = None
            run.lease_expires_at = None
            run.retry_at = None
        session.flush()
        session.refresh(run, attribute_names=["steps"])
        view = run_view(run)
        event = status_event(run, run.steps)
    events.publish(run_id, event)
    return view


def decide(
    sessions: sessionmaker[Session],
    events: EventPublisher,
    run_id: uuid.UUID,
    *,
    approve: bool,
    reason: str | None,
    enqueue: Enqueue,
) -> RunView:
    """Approve or reject the tool call a paused run is waiting on, then resume the run."""
    with session_scope(sessions) as session:
        run = _lock_run(session, run_id)
        if run.status != RunStatus.AWAITING_APPROVAL:
            raise ConflictError(f"run is {run.status}, not awaiting_approval")
        call = session.execute(
            select(Step)
            .where(
                Step.run_id == run_id,
                Step.kind == StepKind.TOOL_CALL,
                Step.status == ToolCallStatus.AWAITING_APPROVAL,
                Step.approval == Approval.PENDING,
            )
            .order_by(Step.seq)
            .limit(1)
            .with_for_update()
        ).scalar_one_or_none()
        if call is None:
            raise ConflictError("no tool call is awaiting approval")
        now = db_now(session)
        call.approval_reason = reason
        call.decided_at = now
        if approve:
            call.approval = Approval.APPROVED
            call.status = ToolCallStatus.PENDING
        else:
            call.approval = Approval.REJECTED
            result = ToolResult.error(
                "rejected by a human reviewer; the tool was not run",
                reason=reason or "no reason given",
            )
            call.status = ToolCallStatus.COMPLETED
            call.result_content = result.content
            call.is_error = True
            call.completed_at = now
        run.status = RunStatus.QUEUED
        run.enqueued_at = now
        session.flush()
        session.refresh(run, attribute_names=["steps"])
        view = run_view(run)
        published = [step_event(call, created=False), status_event(run, run.steps)]
    for event in published:
        events.publish(run_id, event)
    _enqueue_safely(enqueue, run_id)
    return view


@dataclass
class ReapReport:
    requeued: list[uuid.UUID] = field(default_factory=list)
    timed_out: list[uuid.UUID] = field(default_factory=list)
    gave_up: list[uuid.UUID] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {key: [str(item) for item in value] for key, value in self.__dict__.items()}


def reap_stuck_runs(
    sessions: sessionmaker[Session],
    settings: Settings,
    events: EventPublisher,
    enqueue: Enqueue,
    *,
    max_recoveries: int,
    batch_size: int = 100,
) -> ReapReport:
    """Find runs nobody is working on and put them back on the queue.

    * ``running`` with an expired lease: the worker died or hung.
    * ``queued`` for longer than ``QUEUED_STUCK_SECONDS``: the message was lost or never sent.
    * ``retrying`` well past ``retry_at``: the countdown message was lost.
    * Any non-terminal run past its deadline that no live worker holds is failed.
    """
    report = ReapReport()
    published: list[tuple[uuid.UUID, dict[str, Any]]] = []
    with session_scope(sessions) as session:
        now = db_now(session)
        stale = timedelta(seconds=settings.queued_stuck_seconds)
        no_live_lease = or_(Run.lease_owner.is_(None), Run.lease_expires_at < now)

        expired = session.scalars(
            select(Run)
            .where(
                Run.status.not_in([status.value for status in TERMINAL_STATUSES]),
                Run.deadline_at < now,
                no_live_lease,
            )
            .limit(batch_size)
            .with_for_update(skip_locked=True)
        ).all()
        for run in expired:
            _close(
                run,
                now,
                "deadline_exceeded",
                f"run exceeded its {run.timeout_seconds} s wall-clock limit",
            )
            report.timed_out.append(run.id)
            published.append((run.id, status_event(run)))

        stuck = session.scalars(
            select(Run)
            .where(
                Run.deadline_at >= now,
                or_(
                    and_(Run.status == RunStatus.RUNNING, no_live_lease),
                    and_(Run.status == RunStatus.QUEUED, Run.enqueued_at < now - stale),
                    and_(Run.status == RunStatus.RETRYING, Run.retry_at < now - stale),
                ),
            )
            .limit(batch_size)
            .with_for_update(skip_locked=True)
        ).all()
        for run in stuck:
            # Only a lost worker counts as a recovery: a run that keeps killing its worker is
            # eventually failed instead of being retried forever. A lost queue message is not
            # the run's fault (the deadline still bounds it).
            worker_lost = run.status == RunStatus.RUNNING
            if worker_lost and run.recoveries >= max_recoveries:
                _close(run, now, "recovery_limit", f"gave up after {run.recoveries} recoveries")
                report.gave_up.append(run.id)
            else:
                run.status = RunStatus.QUEUED
                run.lease_owner = None
                run.lease_expires_at = None
                run.retry_at = None
                run.recoveries += 1 if worker_lost else 0
                run.enqueued_at = now
                report.requeued.append(run.id)
            published.append((run.id, status_event(run)))
        session.flush()

    for run_id, event in published:
        events.publish(run_id, event)
    for run_id in report.requeued:
        log.warning("reaper: re-enqueueing stuck run %s", run_id)
        _enqueue_safely(enqueue, run_id)
    return report


def _close(run: Run, now: Any, code: str, message: str) -> None:
    run.status = RunStatus.FAILED
    run.finished_at = now
    run.error_code = code
    run.error_message = message
    run.lease_owner = None
    run.lease_expires_at = None
    run.retry_at = None
