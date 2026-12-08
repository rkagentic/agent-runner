"""The agent loop: one step at a time, every step persisted before the next one starts.

``RunExecutor.execute`` is what a Celery task calls. It can be called any number of times for
the same run (redelivery after a crash, a retry, a reaper re-enqueue, a resume after approval):
each call claims the run's lease, rebuilds the transcript from the database and carries on from
the first step that has not been recorded yet.

Exactly-once rules for tools:

* A tool call is identified by ``(run_id, tool_use_id)`` (unique index). Once its result is
  recorded, it is never executed again; resumes reuse the stored result.
* Read-only tools run outside the database transaction and their result is recorded after; a
  crash in between re-runs that read on resume (harmless, and visible as ``attempts > 1``).
* Transactional tools (``create_ticket``) run *inside* the transaction that records their result,
  under the run's row lock and a lease-ownership check, with an idempotency key on the side
  effect. Either the ticket and the result commit together or neither does.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Literal

from pydantic import BaseModel, ValidationError
from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session, sessionmaker

from agent_runner.agent.backoff import backoff_delay
from agent_runner.agent.lease import LeaseKeeper, LeaseLostError
from agent_runner.agent.transcript import build_messages, final_text, tool_use_blocks
from agent_runner.config import Settings
from agent_runner.db import db_now, session_scope
from agent_runner.events import EventPublisher
from agent_runner.llm.base import ModelCallAbortedError, ModelClient, ModelRequest, ModelTurn
from agent_runner.llm.errors import classify
from agent_runner.models import (
    Approval,
    Run,
    RunStatus,
    Step,
    StepKind,
    ToolCallStatus,
)
from agent_runner.schemas import status_event, step_event
from agent_runner.tools.base import (
    ToolContext,
    ToolError,
    ToolResult,
    ToolSpec,
    invalid_input_result,
)
from agent_runner.tools.registry import TOOLS

log = logging.getLogger(__name__)

OutcomeKind = Literal["finished", "paused", "retry", "leased_elsewhere", "not_found", "lease_lost"]

# Stop reasons that end a run, with the error code to record (None means success).
_TERMINAL_STOP_REASONS: dict[str, str | None] = {
    "end_turn": None,
    "stop_sequence": None,
    "max_tokens": "max_tokens",
    "refusal": "refusal",
    "model_context_window_exceeded": "context_window_exceeded",
}


@dataclass(frozen=True)
class Ending:
    """How a run ends: final status, error code and message, and the answer text."""

    status: RunStatus
    code: str | None = None
    message: str | None = None
    output: str | None = None


@dataclass(frozen=True)
class Outcome:
    kind: OutcomeKind
    status: str | None = None
    delay_seconds: float | None = None


class RunExecutor:
    def __init__(
        self,
        *,
        settings: Settings,
        session_factory: sessionmaker[Session],
        model_client: ModelClient,
        events: EventPublisher,
        readonly_engine: Engine,
        tools: dict[str, ToolSpec] | None = None,
        rand: Callable[[], float] | None = None,
    ) -> None:
        self._settings = settings
        self._sessions = session_factory
        self._model = model_client
        self._events = events
        self._readonly_engine = readonly_engine
        self._tools = tools if tools is not None else TOOLS
        self._rand = rand

    # ------------------------------------------------------------------ entry point

    def execute(self, run_id: uuid.UUID, owner: str) -> Outcome:
        claimed = self._claim(run_id, owner)
        if isinstance(claimed, Outcome):
            return claimed
        keeper = LeaseKeeper(
            self._sessions,
            run_id,
            owner,
            lease_seconds=self._settings.lease_seconds,
            interval_seconds=self._settings.heartbeat_interval_seconds,
            deadline_epoch=claimed,
        )
        try:
            with keeper:
                return self._drive(run_id, owner, keeper)
        except LeaseLostError:
            log.warning("run %s: lease lost, leaving the run to its new owner", run_id)
            return Outcome("lease_lost")

    # ------------------------------------------------------------------ claim

    def _claim(self, run_id: uuid.UUID, owner: str) -> Outcome | float:
        """Take the lease, or explain why not. Returns the run deadline (epoch) on success."""
        with session_scope(self._sessions) as session:
            run = session.execute(
                select(Run).where(Run.id == run_id).with_for_update()
            ).scalar_one_or_none()
            if run is None:
                return Outcome("not_found")
            if run.is_terminal:
                return Outcome("finished", run.status)
            if run.status == RunStatus.AWAITING_APPROVAL:
                return Outcome("paused", run.status)
            now = db_now(session)
            if run.lease_owner and run.lease_expires_at and run.lease_expires_at > now:
                return Outcome(
                    "leased_elsewhere", delay_seconds=(run.lease_expires_at - now).total_seconds()
                )
            run.status = RunStatus.RUNNING
            run.lease_owner = owner
            run.lease_expires_at = now + timedelta(seconds=self._settings.lease_seconds)
            run.heartbeat_at = now
            run.started_at = run.started_at or now
            run.retry_at = None
            run.executions += 1
            session.flush()
            event = status_event(run)
            deadline = run.deadline_at.timestamp()
        self._events.publish(run_id, event)
        return deadline

    # ------------------------------------------------------------------ main loop

    def _drive(self, run_id: uuid.UUID, owner: str, keeper: LeaseKeeper) -> Outcome:
        while True:
            keeper.check()
            with session_scope(self._sessions) as session:
                run = session.get_one(Run, run_id)
                steps = list(run.steps)
                now = db_now(session)
            if run.lease_owner != owner:
                raise LeaseLostError(f"lease on run {run_id} is held by {run.lease_owner}")
            if run.cancel_requested:
                return self._finish(
                    run_id, owner, Ending(RunStatus.CANCELLED, "cancelled", "cancelled on request")
                )
            if now >= run.deadline_at:
                return self._finish(
                    run_id,
                    owner,
                    Ending(
                        RunStatus.FAILED,
                        "deadline_exceeded",
                        f"run exceeded its {run.timeout_seconds} s wall-clock limit",
                    ),
                )

            open_call = _first_open_call(steps)
            if open_call is not None:
                outcome = self._handle_tool_call(run, open_call, owner)
                if outcome is not None:
                    return outcome
                continue

            turns = [step for step in steps if step.kind == StepKind.MODEL_TURN]
            if turns and turns[-1].stop_reason in _TERMINAL_STOP_REASONS:
                # The final turn was recorded but the run was not closed (defensive; both
                # normally happen in one transaction).
                return self._finish_from_turn(run_id, owner, turns[-1])
            if run.steps_used >= run.max_steps:
                return self._finish(
                    run_id,
                    owner,
                    Ending(
                        RunStatus.FAILED,
                        "step_budget_exhausted",
                        f"used all {run.max_steps} steps without a final answer",
                    ),
                )

            request = self._build_request(run, steps)
            try:
                turn = self._model.create(request, keeper.should_abort)
            except ModelCallAbortedError:
                continue  # the top of the loop decides: cancelled, deadline or lease lost
            except Exception as exc:  # noqa: BLE001 - every failure is classified below
                return self._handle_model_error(run_id, owner, exc)
            outcome = self._record_turn(run_id, owner, turn)
            if outcome is not None:
                return outcome

    def _build_request(self, run: Run, steps: Sequence[Step]) -> ModelRequest:
        config = run.request_config
        return ModelRequest(
            run_id=run.id,
            model=run.model,
            system=run.system_prompt,
            tools=run.tool_definitions,
            messages=build_messages(run.goal, steps),
            max_tokens=int(config["max_tokens"]),
            effort=str(config["effort"]),
            thinking_display=str(config["thinking_display"]),
            refusal_fallbacks=str(config["refusal_fallbacks"]),
        )

    # ------------------------------------------------------------------ transactions

    @contextmanager
    def _guarded(self, run_id: uuid.UUID, owner: str) -> Iterator[tuple[Session, Run]]:
        """A transaction that holds the run row lock and still owns the lease."""
        with session_scope(self._sessions) as session:
            run = session.execute(
                select(Run).where(Run.id == run_id).with_for_update()
            ).scalar_one()
            if run.lease_owner != owner:
                raise LeaseLostError(f"lease on run {run_id} is held by {run.lease_owner}")
            yield session, run

    def _release(self, run: Run) -> None:
        run.lease_owner = None
        run.lease_expires_at = None

    def _finish(self, run_id: uuid.UUID, owner: str, ending: Ending) -> Outcome:
        with self._guarded(run_id, owner) as (session, run):
            self._close(session, run, ending)
            event = status_event(run)
        self._events.publish(run_id, event)
        log.info("run %s finished: %s %s", run_id, ending.status, ending.code or "")
        return Outcome("finished", ending.status)

    def _close(self, session: Session, run: Run, ending: Ending) -> None:
        run.status = ending.status
        run.finished_at = db_now(session)
        run.retry_at = None
        if ending.status != RunStatus.SUCCEEDED:
            run.error_code = ending.code
            run.error_message = ending.message
        if ending.output is not None:
            run.final_output = ending.output
        self._release(run)
        session.flush()

    def _finish_from_turn(self, run_id: uuid.UUID, owner: str, turn: Step) -> Outcome:
        return self._finish(run_id, owner, _turn_ending(turn.stop_reason, turn.content or [], None))

    # ------------------------------------------------------------------ model turns

    def _record_turn(self, run_id: uuid.UUID, owner: str, turn: ModelTurn) -> Outcome | None:
        """Persist a model turn (and its tool calls) and, if it ends the run, close the run."""
        events: list[dict[str, Any]] = []
        outcome: Outcome | None = None
        with self._guarded(run_id, owner) as (session, run):
            seq = _next_seq(session, run_id)
            turn_step = Step(
                run_id=run_id,
                seq=seq,
                kind=StepKind.MODEL_TURN,
                content=turn.content,
                stop_reason=turn.stop_reason,
                usage=turn.usage,
                model=turn.model,
            )
            session.add(turn_step)
            run.steps_used += 1
            run.consecutive_model_errors = 0
            run.last_error = None
            _add_usage(run, turn.usage)

            created = [turn_step]
            calls = tool_use_blocks(turn.content) if turn.stop_reason == "tool_use" else []
            for offset, block in enumerate(calls, start=1):
                call = Step(
                    run_id=run_id,
                    seq=seq + offset,
                    kind=StepKind.TOOL_CALL,
                    turn_seq=seq,
                    tool_use_id=str(block["id"]),
                    tool_name=str(block.get("name", "")),
                    tool_input=block.get("input") if isinstance(block.get("input"), dict) else None,
                    status=ToolCallStatus.PENDING,
                    attempts=0,
                )
                if call.tool_input is None:
                    # Not an object at all: record the raw value as an error result right away.
                    result = ToolResult.error("INVALID_INPUT", input=block.get("input"))
                    _complete_call(call, result, db_now(session))
                session.add(call)
                created.append(call)
            session.flush()

            ending: Ending | None = None
            if turn.stop_reason in _TERMINAL_STOP_REASONS:
                ending = _turn_ending(turn.stop_reason, turn.content, turn.stop_details)
            elif turn.stop_reason == "tool_use" and not calls:
                ending = Ending(
                    RunStatus.FAILED,
                    "no_tool_calls",
                    "the model stopped for tool use but sent no tool calls",
                )
            elif turn.stop_reason not in ("tool_use", "pause_turn"):
                ending = Ending(
                    RunStatus.FAILED,
                    "unexpected_stop_reason",
                    f"unexpected stop_reason {turn.stop_reason!r}",
                )
            if ending is not None:
                self._close(session, run, ending)
                outcome = Outcome("finished", ending.status)

            events.extend(step_event(step, created=True) for step in created)
            events.append(status_event(run))
        for event in events:
            self._events.publish(run_id, event)
        return outcome

    def _handle_model_error(self, run_id: uuid.UUID, owner: str, exc: Exception) -> Outcome:
        verdict = classify(exc)
        if not verdict.retryable:
            log.warning("run %s: non-retryable model error: %s", run_id, verdict.message)
            return self._finish(
                run_id, owner, Ending(RunStatus.FAILED, "model_error", verdict.message)
            )

        with self._guarded(run_id, owner) as (session, run):
            run.consecutive_model_errors += 1
            run.model_retries += 1
            run.last_error = verdict.message
            if run.consecutive_model_errors > self._settings.model_retry_max:
                self._close(
                    session,
                    run,
                    Ending(
                        RunStatus.FAILED,
                        "model_unavailable",
                        f"gave up after {run.consecutive_model_errors} consecutive transient "
                        f"errors; last: {verdict.message}",
                    ),
                )
                event = status_event(run)
                outcome = Outcome("finished", RunStatus.FAILED)
            else:
                delay = backoff_delay(
                    run.consecutive_model_errors - 1,
                    base=self._settings.model_retry_base_seconds,
                    cap=self._settings.model_retry_cap_seconds,
                    retry_after=verdict.retry_after,
                    **({"rand": self._rand} if self._rand else {}),
                )
                run.status = RunStatus.RETRYING
                run.retry_at = db_now(session) + timedelta(seconds=delay)
                self._release(run)
                session.flush()
                event = status_event(run)
                outcome = Outcome("retry", RunStatus.RETRYING, delay_seconds=delay)
        log.info("run %s: transient model error (%s); %s", run_id, verdict.code, outcome.kind)
        self._events.publish(run_id, event)
        return outcome

    # ------------------------------------------------------------------ tool calls

    def _handle_tool_call(self, run: Run, call: Step, owner: str) -> Outcome | None:
        """Advance one open tool call. Returns an outcome only when the run pauses."""
        spec = self._tools.get(call.tool_name or "")
        if spec is None or call.tool_name not in run.tools:
            self._record_result(
                run.id,
                owner,
                call.id,
                ToolResult.error(
                    f"tool {call.tool_name!r} is not available in this run",
                    available=sorted(run.tools),
                ),
            )
            return None
        try:
            params = spec.parse_input(call.tool_input)
        except ValidationError as exc:
            self._record_result(run.id, owner, call.id, invalid_input_result(call.tool_input, exc))
            return None

        if spec.requires_approval and call.approval != Approval.APPROVED:
            return self._pause_for_approval(run.id, owner, call.id)

        self._mark_running(run.id, owner, call.id)
        if spec.transactional:
            self._run_transactional(run.id, owner, call, spec, params)
        else:
            result = self._invoke(spec, params, self._context(run.id, call, None))
            self._record_result(run.id, owner, call.id, result)
        return None

    def _context(self, run_id: uuid.UUID, call: Step, session: Session | None) -> ToolContext:
        return ToolContext(
            run_id=run_id,
            tool_use_id=call.tool_use_id or "",
            settings=self._settings,
            readonly_engine=self._readonly_engine,
            session=session,
        )

    def _invoke(self, spec: ToolSpec, params: BaseModel, ctx: ToolContext) -> ToolResult:
        started = time.monotonic()
        try:
            result = spec.execute(params, ctx)
        except ToolError as exc:
            result = ToolResult.error(str(exc))
        except Exception as exc:
            if ctx.session is not None:
                raise  # let the transaction roll back; the caller records the error
            log.exception("tool %s failed", spec.name)
            result = ToolResult.error(f"internal error in {spec.name}: {type(exc).__name__}")
        log.info(
            "tool %s for run %s took %.0f ms (error=%s)",
            spec.name,
            ctx.run_id,
            (time.monotonic() - started) * 1000,
            result.is_error,
        )
        return result

    def _run_transactional(
        self, run_id: uuid.UUID, owner: str, call: Step, spec: ToolSpec, params: BaseModel
    ) -> None:
        try:
            with self._guarded(run_id, owner) as (session, _run):
                result = self._invoke(spec, params, self._context(run_id, call, session))
                step = session.get_one(Step, call.id)
                _complete_call(step, result, db_now(session))
                session.flush()
                event = step_event(step, created=False)
        except LeaseLostError:
            raise
        except Exception as exc:
            log.exception("transactional tool %s failed for run %s", spec.name, run_id)
            self._record_result(
                run_id,
                owner,
                call.id,
                ToolResult.error(f"internal error in {spec.name}: {type(exc).__name__}"),
            )
            return
        self._events.publish(run_id, event)

    def _mark_running(self, run_id: uuid.UUID, owner: str, step_id: int) -> None:
        with self._guarded(run_id, owner) as (session, _run):
            step = session.get_one(Step, step_id)
            step.status = ToolCallStatus.RUNNING
            step.attempts += 1
            step.started_at = db_now(session)
            session.flush()
            event = step_event(step, created=False)
        self._events.publish(run_id, event)

    def _record_result(
        self, run_id: uuid.UUID, owner: str, step_id: int, result: ToolResult
    ) -> None:
        with self._guarded(run_id, owner) as (session, _run):
            step = session.get_one(Step, step_id)
            _complete_call(step, result, db_now(session))
            session.flush()
            event = step_event(step, created=False)
        self._events.publish(run_id, event)

    def _pause_for_approval(self, run_id: uuid.UUID, owner: str, step_id: int) -> Outcome:
        with self._guarded(run_id, owner) as (session, run):
            step = session.get_one(Step, step_id)
            step.status = ToolCallStatus.AWAITING_APPROVAL
            step.approval = Approval.PENDING
            run.status = RunStatus.AWAITING_APPROVAL
            self._release(run)
            session.flush()
            events = [step_event(step, created=False), status_event(run, [step])]
        for event in events:
            self._events.publish(run_id, event)
        log.info("run %s paused for approval of %s", run_id, step_id)
        return Outcome("paused", RunStatus.AWAITING_APPROVAL)


# ---------------------------------------------------------------------- helpers


def _first_open_call(steps: Sequence[Step]) -> Step | None:
    """The first tool call of the latest model turn that has no result yet."""
    turns = [step for step in steps if step.kind == StepKind.MODEL_TURN]
    if not turns or turns[-1].stop_reason != "tool_use":
        return None
    latest = turns[-1].seq
    calls = sorted(
        (s for s in steps if s.kind == StepKind.TOOL_CALL and s.turn_seq == latest),
        key=lambda s: s.seq,
    )
    return next((call for call in calls if call.status != ToolCallStatus.COMPLETED), None)


def _next_seq(session: Session, run_id: uuid.UUID) -> int:
    current = session.execute(
        select(func.coalesce(func.max(Step.seq), 0)).where(Step.run_id == run_id)
    ).scalar_one()
    return int(current) + 1


def _complete_call(step: Step, result: ToolResult, now: Any) -> None:
    step.status = ToolCallStatus.COMPLETED
    step.result_content = result.content
    step.is_error = result.is_error
    step.completed_at = now


def _add_usage(run: Run, usage: dict[str, Any]) -> None:
    run.input_tokens += int(usage.get("input_tokens") or 0)
    run.output_tokens += int(usage.get("output_tokens") or 0)
    run.cache_creation_input_tokens += int(usage.get("cache_creation_input_tokens") or 0)
    run.cache_read_input_tokens += int(usage.get("cache_read_input_tokens") or 0)


def _turn_ending(
    stop_reason: str | None,
    content: list[dict[str, Any]],
    stop_details: dict[str, Any] | None,
) -> Ending:
    """How a run-ending turn ends the run.

    Partial output from a refused or truncated turn is not reported as the run's answer.
    """
    code = _TERMINAL_STOP_REASONS.get(stop_reason or "")
    if code is None:
        return Ending(RunStatus.SUCCEEDED, output=final_text(content) or None)
    if code == "refusal":
        category = (stop_details or {}).get("category")
        return Ending(RunStatus.FAILED, code, f"the model declined (category: {category})")
    if code == "max_tokens":
        return Ending(
            RunStatus.FAILED,
            code,
            "the response hit max_tokens; tool calls in a truncated turn are not run",
        )
    return Ending(RunStatus.FAILED, code, f"stopped with {stop_reason}")
