"""API request and response models, and the builders that turn ORM rows into them."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agent_runner.models import Approval, Run, Step, StepKind, ToolCallStatus


class RunCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    goal: str = Field(min_length=1, max_length=20_000, description="What the agent should do.")
    tools: list[str] = Field(
        min_length=1, description="Allowlist of tool names this run may call (see GET /tools)."
    )
    max_steps: int | None = Field(
        default=None, ge=1, description="Step budget: the maximum number of model turns."
    )
    timeout_seconds: int | None = Field(
        default=None, ge=1, description="Wall-clock limit for the whole run, from creation."
    )


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str | None = Field(default=None, max_length=2000)


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int
    cache_read_input_tokens: int


class RunError(BaseModel):
    code: str
    message: str | None


class PendingApproval(BaseModel):
    seq: int
    tool_use_id: str
    tool_name: str
    input: dict[str, Any] | None


class StepView(BaseModel):
    seq: int
    kind: str
    created_at: datetime
    # model_turn
    model: str | None = None
    stop_reason: str | None = None
    content: list[dict[str, Any]] | None = None
    usage: dict[str, Any] | None = None
    # tool_call
    turn_seq: int | None = None
    tool_use_id: str | None = None
    tool_name: str | None = None
    input: dict[str, Any] | None = None
    status: str | None = None
    approval: str | None = None
    approval_reason: str | None = None
    result: str | None = None
    is_error: bool | None = None
    attempts: int | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None


class RunView(BaseModel):
    id: uuid.UUID
    status: str
    goal: str
    tools: list[str]
    model: str
    model_backend: str
    max_steps: int
    steps_used: int
    timeout_seconds: int
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    deadline_at: datetime
    retry_at: datetime | None
    cancel_requested: bool
    executions: int
    recoveries: int
    model_retries: int
    last_error: str | None
    usage: Usage
    final_output: str | None
    error: RunError | None
    pending_approval: PendingApproval | None
    steps: list[StepView] | None = None


class ToolView(BaseModel):
    name: str
    description: str
    requires_approval: bool
    input_schema: dict[str, Any]


def _display_content(content: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """Content for display: opaque thinking signatures and redacted data are left out."""
    if content is None:
        return None
    return [
        {key: value for key, value in block.items() if key not in ("signature", "data")}
        for block in content
    ]


def step_view(step: Step) -> StepView:
    if step.kind == StepKind.MODEL_TURN:
        return StepView(
            seq=step.seq,
            kind=step.kind,
            created_at=step.created_at,
            model=step.model,
            stop_reason=step.stop_reason,
            content=_display_content(step.content),
            usage=step.usage,
        )
    return StepView(
        seq=step.seq,
        kind=step.kind,
        created_at=step.created_at,
        turn_seq=step.turn_seq,
        tool_use_id=step.tool_use_id,
        tool_name=step.tool_name,
        input=step.tool_input,
        status=step.status,
        approval=step.approval,
        approval_reason=step.approval_reason,
        result=step.result_content,
        is_error=step.is_error,
        attempts=step.attempts,
        started_at=step.started_at,
        completed_at=step.completed_at,
    )


def pending_approval(steps: Sequence[Step]) -> PendingApproval | None:
    for step in steps:
        if (
            step.kind == StepKind.TOOL_CALL
            and step.status == ToolCallStatus.AWAITING_APPROVAL
            and step.approval == Approval.PENDING
        ):
            return PendingApproval(
                seq=step.seq,
                tool_use_id=step.tool_use_id or "",
                tool_name=step.tool_name or "",
                input=step.tool_input,
            )
    return None


def run_view(
    run: Run, steps: Sequence[Step] | None = None, *, include_steps: bool = True
) -> RunView:
    ordered = sorted(steps if steps is not None else run.steps, key=lambda s: s.seq)
    return RunView(
        id=run.id,
        status=run.status,
        goal=run.goal,
        tools=list(run.tools),
        model=run.model,
        model_backend=run.model_backend,
        max_steps=run.max_steps,
        steps_used=run.steps_used,
        timeout_seconds=run.timeout_seconds,
        created_at=run.created_at,
        updated_at=run.updated_at,
        started_at=run.started_at,
        finished_at=run.finished_at,
        deadline_at=run.deadline_at,
        retry_at=run.retry_at,
        cancel_requested=run.cancel_requested,
        executions=run.executions,
        recoveries=run.recoveries,
        model_retries=run.model_retries,
        last_error=run.last_error,
        usage=Usage(
            input_tokens=run.input_tokens,
            output_tokens=run.output_tokens,
            cache_creation_input_tokens=run.cache_creation_input_tokens,
            cache_read_input_tokens=run.cache_read_input_tokens,
        ),
        final_output=run.final_output,
        error=RunError(code=run.error_code, message=run.error_message) if run.error_code else None,
        pending_approval=pending_approval(ordered),
        steps=[step_view(step) for step in ordered] if include_steps else None,
    )


def status_event(run: Run, steps: Sequence[Step] = ()) -> dict[str, Any]:
    view = run_view(run, steps, include_steps=False)
    return {"type": "run.status", "run": view.model_dump(mode="json", exclude={"steps"})}


def step_event(step: Step, *, created: bool) -> dict[str, Any]:
    return {
        "type": "step.created" if created else "step.updated",
        "step": step_view(step).model_dump(mode="json"),
    }
