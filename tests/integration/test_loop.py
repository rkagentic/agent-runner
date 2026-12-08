"""The agent loop against real PostgreSQL, driven in-process with the scripted fake model.

``RunExecutor.execute`` is what the Celery task calls; calling it directly makes every branch
deterministic. ``test_worker.py`` repeats the important paths through a real Celery worker.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections.abc import Callable
from datetime import timedelta
from typing import Any

import pytest
from pydantic import BaseModel
from sqlalchemy import update

from agent_runner import services
from agent_runner.agent.executor import RunExecutor
from agent_runner.agent.transcript import build_messages
from agent_runner.config import get_settings
from agent_runner.db import db_now, get_readonly_engine, get_session_factory, session_scope
from agent_runner.llm.base import ModelRequest, ModelTurn
from agent_runner.llm.fake import InMemoryScriptStore, ScriptedModelClient
from agent_runner.models import Approval, Run, RunStatus, StepKind, ToolCallStatus
from agent_runner.tools.base import ToolContext, ToolResult, ToolSpec
from agent_runner.tools.registry import TOOLS
from tests.helpers import (
    RecordingEnqueue,
    RecordingPublisher,
    load_run,
    new_run,
    ticket_count,
    tool_calls,
    unique_goal,
)

pytestmark = pytest.mark.usefixtures("database")


class SimulatedCrash(BaseException):
    """Not an ``Exception``: nothing in the loop catches it, like a SIGKILL mid-step."""


class CrashingModel:
    """Delegates to the fake, but "dies" on chosen call numbers (1-based)."""

    def __init__(self, inner: ScriptedModelClient, crash_on: set[int]) -> None:
        self.inner = inner
        self.crash_on = crash_on
        self.calls = 0
        self.requests: list[ModelRequest] = []

    def create(self, request: ModelRequest, should_abort: Callable[[], bool]) -> ModelTurn:
        self.calls += 1
        self.requests.append(request)
        if self.calls in self.crash_on:
            raise SimulatedCrash
        return self.inner.create(request, should_abort)


@pytest.fixture
def store() -> InMemoryScriptStore:
    return InMemoryScriptStore()


@pytest.fixture
def publisher() -> RecordingPublisher:
    return RecordingPublisher()


@pytest.fixture
def make_executor(
    store: InMemoryScriptStore, publisher: RecordingPublisher
) -> Callable[..., RunExecutor]:
    def make(model: Any = None, tools: dict[str, ToolSpec] | None = None) -> RunExecutor:
        return RunExecutor(
            settings=get_settings(),
            session_factory=get_session_factory(),
            model_client=model or ScriptedModelClient(store),
            events=publisher,
            readonly_engine=get_readonly_engine(),
            tools=tools,
            rand=lambda: 0.5,
        )

    return make


@pytest.fixture
def executor(make_executor: Callable[..., RunExecutor]) -> RunExecutor:
    return make_executor()


def owner() -> str:
    return f"test:{uuid.uuid4().hex[:8]}"


def scripted(store: InMemoryScriptStore, label: str, script: list[dict[str, Any]]) -> str:
    goal = unique_goal(label)
    store.register(goal, script)
    return goal


def tool_use(name: str, tool_input: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"content": [{"type": "tool_use", "name": name, "input": tool_input}], **extra}


def answer(text: str = "done", **extra: Any) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], **extra}


def expire_lease(run_id: uuid.UUID) -> None:
    with session_scope() as session:
        now = db_now(session)
        session.execute(
            update(Run).where(Run.id == run_id).values(lease_expires_at=now - timedelta(seconds=1))
        )


# ---------------------------------------------------------------------- happy path


def test_default_script_runs_to_completion(
    executor: RunExecutor, publisher: RecordingPublisher
) -> None:
    run = new_run(unique_goal("Top products by revenue"), ["describe_schema", "sql_query"])

    outcome = executor.execute(run.id, owner())

    assert (outcome.kind, outcome.status) == ("finished", RunStatus.SUCCEEDED)
    final, steps = load_run(run.id)
    assert final.status == RunStatus.SUCCEEDED
    assert [step.kind for step in steps] == [
        StepKind.MODEL_TURN,
        StepKind.TOOL_CALL,
        StepKind.MODEL_TURN,
        StepKind.TOOL_CALL,
        StepKind.MODEL_TURN,
    ]
    calls = tool_calls(steps)
    assert [call.tool_name for call in calls] == ["describe_schema", "sql_query"]
    assert all(call.status == ToolCallStatus.COMPLETED and not call.is_error for call in calls)
    assert all(call.attempts == 1 for call in calls)
    rows = json.loads(calls[1].result_content or "{}")["rows"]
    assert len(rows) == 3
    assert final.final_output
    assert final.final_output.startswith("[fake model]")
    assert final.steps_used == 3
    assert final.input_tokens > 0
    assert final.output_tokens > 0
    assert final.lease_owner is None
    # The thinking block is stored verbatim, signature included, for replay.
    assert steps[0].content
    assert steps[0].content[0]["signature"] == "fake"
    types = publisher.types()
    assert types.count("step.created") == 5
    assert "step.updated" in types
    assert types[-1] == "run.status"


def test_finished_runs_are_not_executed_again(executor: RunExecutor) -> None:
    run = new_run(unique_goal("done twice"), ["describe_schema", "sql_query"])
    executor.execute(run.id, owner())
    again = executor.execute(run.id, owner())
    assert (again.kind, again.status) == ("finished", RunStatus.SUCCEEDED)
    assert len(load_run(run.id)[1]) == 5


def test_unknown_run(executor: RunExecutor) -> None:
    assert executor.execute(uuid.uuid4(), owner()).kind == "not_found"


# ---------------------------------------------------------------------- model errors


def test_transient_errors_back_off_then_succeed(
    executor: RunExecutor, store: InMemoryScriptStore
) -> None:
    goal = scripted(store, "flaky", [answer("ok", errors=[529, 429, "connection"])])
    run = new_run(goal, ["describe_schema"])

    delays = []
    for _ in range(3):
        outcome = executor.execute(run.id, owner())
        assert (outcome.kind, outcome.status) == ("retry", RunStatus.RETRYING)
        assert outcome.delay_seconds is not None
        delays.append(outcome.delay_seconds)
        retrying, _ = load_run(run.id)
        assert retrying.status == RunStatus.RETRYING
        assert retrying.lease_owner is None
        assert retrying.retry_at is not None

    # Equal jitter with rand=0.5: 0.75 x base x 2^n; the 429's retry-after (1 s) wins.
    assert delays == pytest.approx([0.15, 1.0, 0.6])
    outcome = executor.execute(run.id, owner())
    assert outcome.status == RunStatus.SUCCEEDED
    final, _ = load_run(run.id)
    assert final.model_retries == 3
    assert final.consecutive_model_errors == 0
    assert final.last_error is None


def test_transient_errors_give_up_after_the_retry_limit(
    executor: RunExecutor, store: InMemoryScriptStore
) -> None:
    retry_max = get_settings().model_retry_max
    goal = scripted(store, "down", [answer(errors=[529] * (retry_max + 1))])
    run = new_run(goal, ["describe_schema"])
    for _ in range(retry_max):
        assert executor.execute(run.id, owner()).kind == "retry"
    outcome = executor.execute(run.id, owner())
    assert outcome.status == RunStatus.FAILED
    final, _ = load_run(run.id)
    assert final.error_code == "model_unavailable"
    assert "OverloadedError (529)" in (final.error_message or "")


def test_non_retryable_error_fails_the_run(
    executor: RunExecutor, store: InMemoryScriptStore
) -> None:
    goal = scripted(store, "bad request", [answer(errors=[400])])
    run = new_run(goal, ["describe_schema"])
    outcome = executor.execute(run.id, owner())
    assert outcome.status == RunStatus.FAILED
    final, steps = load_run(run.id)
    assert final.error_code == "model_error"
    assert "400" in (final.error_message or "")
    assert steps == []


@pytest.mark.parametrize(
    ("entry", "code"),
    [
        (
            {
                "stop_reason": "refusal",
                "stop_details": {"type": "refusal", "category": "cyber", "explanation": None},
                "content": [{"type": "text", "text": "partial"}],
            },
            "refusal",
        ),
        (
            {
                "stop_reason": "max_tokens",
                "content": [{"type": "tool_use", "name": "describe_schema", "input": {}}],
            },
            "max_tokens",
        ),
    ],
)
def test_refusal_and_max_tokens_fail_without_running_tools(
    executor: RunExecutor, store: InMemoryScriptStore, entry: dict[str, Any], code: str
) -> None:
    goal = scripted(store, code, [entry])
    run = new_run(goal, ["describe_schema"])
    executor.execute(run.id, owner())
    final, steps = load_run(run.id)
    assert final.status == RunStatus.FAILED
    assert final.error_code == code
    assert final.final_output is None
    assert tool_calls(steps) == []


# ---------------------------------------------------------------------- limits


def test_step_budget(executor: RunExecutor, store: InMemoryScriptStore) -> None:
    goal = scripted(store, "loops forever", [tool_use("describe_schema", {})] * 10)
    run = new_run(goal, ["describe_schema"], max_steps=2)
    executor.execute(run.id, owner())
    final, steps = load_run(run.id)
    assert final.status == RunStatus.FAILED
    assert final.error_code == "step_budget_exhausted"
    assert final.steps_used == 2
    # Both turns' tool calls were answered before the budget check stopped the loop.
    assert len(tool_calls(steps)) == 2
    assert all(call.status == ToolCallStatus.COMPLETED for call in tool_calls(steps))


def test_wall_clock_timeout_interrupts_a_slow_model_call(
    executor: RunExecutor, store: InMemoryScriptStore
) -> None:
    goal = scripted(store, "slow", [answer(delay_seconds=30)])
    run = new_run(goal, ["describe_schema"], timeout_seconds=1)
    started = time.monotonic()
    executor.execute(run.id, owner())
    assert time.monotonic() - started < 10
    final, _ = load_run(run.id)
    assert final.status == RunStatus.FAILED
    assert final.error_code == "deadline_exceeded"


# ---------------------------------------------------------------------- cancellation


def test_cancel_is_noticed_between_steps(
    make_executor: Callable[..., RunExecutor], store: InMemoryScriptStore
) -> None:
    """A tool that requests cancellation: the loop must stop before the next model call."""
    goal = scripted(store, "cancel me", [tool_use("describe_schema", {}), answer()])
    run = new_run(goal, ["describe_schema"])

    def cancelling_tool(params: BaseModel, ctx: ToolContext) -> ToolResult:
        services.cancel_run(get_session_factory(), RecordingPublisher(), ctx.run_id)
        return ToolResult.ok({"tables": []})

    tools = dict(TOOLS)
    tools["describe_schema"] = ToolSpec(
        name="describe_schema",
        description="test double",
        input_model=TOOLS["describe_schema"].input_model,
        execute=cancelling_tool,
    )
    outcome = make_executor(tools=tools).execute(run.id, owner())
    assert outcome.status == RunStatus.CANCELLED
    final, steps = load_run(run.id)
    assert final.status == RunStatus.CANCELLED
    assert final.error_code == "cancelled"
    assert [step.kind for step in steps] == [StepKind.MODEL_TURN, StepKind.TOOL_CALL]


def test_cancel_interrupts_a_model_call_in_flight(
    executor: RunExecutor, store: InMemoryScriptStore
) -> None:
    goal = scripted(store, "long call", [answer(delay_seconds=60)])
    run = new_run(goal, ["describe_schema"])
    result: dict[str, Any] = {}
    worker = threading.Thread(
        target=lambda: result.update(outcome=executor.execute(run.id, owner()))
    )
    worker.start()
    time.sleep(1.0)
    view = services.cancel_run(get_session_factory(), RecordingPublisher(), run.id)
    assert view.cancel_requested
    assert view.status == RunStatus.RUNNING  # a live worker holds the lease
    worker.join(timeout=10)
    assert not worker.is_alive()
    assert result["outcome"].status == RunStatus.CANCELLED


def test_cancel_without_a_live_worker_is_immediate() -> None:
    run = new_run(unique_goal("queued"), ["describe_schema"])
    view = services.cancel_run(get_session_factory(), RecordingPublisher(), run.id)
    assert view.status == RunStatus.CANCELLED
    with pytest.raises(services.ConflictError):
        services.cancel_run(get_session_factory(), RecordingPublisher(), run.id)


# ---------------------------------------------------------------------- approvals


TICKET = {"title": "Restock widgets", "body": "Stock is low.", "priority": "high"}


def test_approval_then_resume(executor: RunExecutor, store: InMemoryScriptStore) -> None:
    goal = scripted(store, "ticket", [tool_use("create_ticket", TICKET), answer("filed")])
    run = new_run(goal, ["create_ticket"])

    paused = executor.execute(run.id, owner())
    assert (paused.kind, paused.status) == ("paused", RunStatus.AWAITING_APPROVAL)
    view = services.get_run(get_session_factory(), run.id)
    assert view.pending_approval is not None
    assert view.pending_approval.tool_name == "create_ticket"
    assert view.pending_approval.input == TICKET
    assert ticket_count(run.id) == 0
    # Paused runs are not picked up by stray deliveries.
    assert executor.execute(run.id, owner()).kind == "paused"

    enqueue = RecordingEnqueue()
    decided = services.decide(
        get_session_factory(),
        RecordingPublisher(),
        run.id,
        approve=True,
        reason="ok",
        enqueue=enqueue,
    )
    assert decided.status == RunStatus.QUEUED
    assert enqueue.calls == [run.id]

    assert executor.execute(run.id, owner()).status == RunStatus.SUCCEEDED
    final, steps = load_run(run.id)
    call = tool_calls(steps)[0]
    assert call.approval == Approval.APPROVED
    assert call.approval_reason == "ok"
    assert call.attempts == 1
    assert not call.is_error
    assert json.loads(call.result_content or "{}")["created"] is True
    assert ticket_count(run.id) == 1
    assert final.final_output == "filed"


def test_rejection_is_sent_to_the_model_as_an_error(
    executor: RunExecutor, store: InMemoryScriptStore
) -> None:
    goal = scripted(store, "ticket", [tool_use("create_ticket", TICKET), answer("understood")])
    run = new_run(goal, ["create_ticket"])
    executor.execute(run.id, owner())
    services.decide(
        get_session_factory(),
        RecordingPublisher(),
        run.id,
        approve=False,
        reason="duplicate of an open ticket",
        enqueue=RecordingEnqueue(),
    )
    assert executor.execute(run.id, owner()).status == RunStatus.SUCCEEDED

    final, steps = load_run(run.id)
    assert ticket_count(run.id) == 0
    call = tool_calls(steps)[0]
    assert call.approval == Approval.REJECTED
    assert call.attempts == 0
    assert call.is_error
    replayed = build_messages(final.goal, steps)
    tool_result = replayed[2]["content"][0]
    assert tool_result["type"] == "tool_result"
    assert tool_result["is_error"] is True
    assert "rejected by a human reviewer" in tool_result["content"]
    assert "duplicate of an open ticket" in tool_result["content"]


def test_decisions_need_a_paused_run() -> None:
    run = new_run(unique_goal("not paused"), ["create_ticket"])
    with pytest.raises(services.ConflictError):
        services.decide(
            get_session_factory(),
            RecordingPublisher(),
            run.id,
            approve=True,
            reason=None,
            enqueue=RecordingEnqueue(),
        )


# ---------------------------------------------------------------------- tool input problems


def test_invalid_tool_input_goes_back_to_the_model(
    executor: RunExecutor, store: InMemoryScriptStore
) -> None:
    goal = scripted(store, "bad input", [tool_use("sql_query", {"query": "SELECT 1"}), answer()])
    run = new_run(goal, ["sql_query"])
    assert executor.execute(run.id, owner()).status == RunStatus.SUCCEEDED
    call = tool_calls(load_run(run.id)[1])[0]
    assert call.is_error
    assert call.attempts == 0
    assert "INVALID_INPUT" in (call.result_content or "")


def test_tools_outside_the_allowlist_are_refused(
    executor: RunExecutor, store: InMemoryScriptStore
) -> None:
    goal = scripted(store, "sneaky", [tool_use("create_ticket", TICKET), answer()])
    run = new_run(goal, ["describe_schema"])
    assert executor.execute(run.id, owner()).status == RunStatus.SUCCEEDED
    call = tool_calls(load_run(run.id)[1])[0]
    assert call.is_error
    assert "not available" in (call.result_content or "")
    assert ticket_count(run.id) == 0


# ---------------------------------------------------------------------- durability


def test_resume_after_a_crash_replays_the_transcript_and_skips_completed_tools(
    make_executor: Callable[..., RunExecutor], store: InMemoryScriptStore
) -> None:
    goal = scripted(
        store,
        "crash",
        [
            tool_use("describe_schema", {}),
            tool_use("sql_query", {"sql": "SELECT count(*) AS n FROM customers"}),
            answer("60 customers"),
        ],
    )
    run = new_run(goal, ["describe_schema", "sql_query"])
    # Third model call: both tools have completed, the final answer is in flight.
    crashing = CrashingModel(ScriptedModelClient(store), crash_on={3})
    with pytest.raises(SimulatedCrash):
        make_executor(model=crashing).execute(run.id, "worker-a")

    crashed, steps = load_run(run.id)
    assert crashed.status == RunStatus.RUNNING
    assert crashed.lease_owner == "worker-a"
    assert len(tool_calls(steps)) == 2

    second = make_executor()
    # The dead worker's lease is still live: a redelivered message must wait, not barge in.
    outcome = second.execute(run.id, "worker-b")
    assert outcome.kind == "leased_elsewhere"
    assert outcome.delay_seconds is not None
    assert outcome.delay_seconds > 0
    expire_lease(run.id)

    assert second.execute(run.id, "worker-b").status == RunStatus.SUCCEEDED
    final, steps = load_run(run.id)
    assert final.final_output == "60 customers"
    assert final.executions == 2
    assert [call.attempts for call in tool_calls(steps)] == [1, 1]
    assert len([s for s in steps if s.kind == StepKind.MODEL_TURN]) == 3


def test_crash_after_a_read_only_tool_ran_reruns_only_that_read(
    make_executor: Callable[..., RunExecutor], store: InMemoryScriptStore
) -> None:
    """Documented at-least-once case: the result was never recorded, so the read runs again."""
    goal = scripted(store, "crash in tool", [tool_use("describe_schema", {}), answer()])
    run = new_run(goal, ["describe_schema"])
    executions = []

    def crash_after_running(params: BaseModel, ctx: ToolContext) -> ToolResult:
        executions.append(ctx.tool_use_id)
        if len(executions) == 1:
            raise SimulatedCrash
        return ToolResult.ok({"tables": []})

    tools = dict(TOOLS)
    tools["describe_schema"] = ToolSpec(
        name="describe_schema",
        description="test double",
        input_model=TOOLS["describe_schema"].input_model,
        execute=crash_after_running,
    )
    with pytest.raises(SimulatedCrash):
        make_executor(tools=tools).execute(run.id, "worker-a")
    expire_lease(run.id)
    assert make_executor(tools=tools).execute(run.id, "worker-b").status == RunStatus.SUCCEEDED
    call = tool_calls(load_run(run.id)[1])[0]
    assert call.attempts == 2
    assert len(executions) == 2


def test_crash_inside_a_transactional_tool_leaves_no_side_effect(
    make_executor: Callable[..., RunExecutor], store: InMemoryScriptStore
) -> None:
    goal = scripted(store, "crash in ticket", [tool_use("create_ticket", TICKET), answer()])
    run = new_run(goal, ["create_ticket"])
    executor = make_executor()
    executor.execute(run.id, "worker-a")
    services.decide(
        get_session_factory(),
        RecordingPublisher(),
        run.id,
        approve=True,
        reason=None,
        enqueue=RecordingEnqueue(),
    )
    real = TOOLS["create_ticket"]

    def insert_then_crash(params: BaseModel, ctx: ToolContext) -> ToolResult:
        real.execute(params, ctx)
        raise SimulatedCrash  # before the transaction commits

    tools = dict(TOOLS)
    tools["create_ticket"] = ToolSpec(
        name="create_ticket",
        description="test double",
        input_model=real.input_model,
        execute=insert_then_crash,
        requires_approval=True,
        transactional=True,
    )
    with pytest.raises(SimulatedCrash):
        make_executor(tools=tools).execute(run.id, "worker-b")
    assert ticket_count(run.id) == 0  # the insert rolled back with the step update

    expire_lease(run.id)
    assert executor.execute(run.id, "worker-c").status == RunStatus.SUCCEEDED
    assert ticket_count(run.id) == 1
    call = tool_calls(load_run(run.id)[1])[0]
    assert call.attempts == 2  # the attempt counter is committed before the tool runs
    assert json.loads(call.result_content or "{}")["created"] is True


def test_a_stale_owner_cannot_write_after_losing_the_lease(
    make_executor: Callable[..., RunExecutor], store: InMemoryScriptStore
) -> None:
    goal = scripted(store, "fenced", [tool_use("describe_schema", {}), answer()])
    run = new_run(goal, ["describe_schema"])
    takeover = threading.Event()

    class StealingModel:
        """Another worker takes the lease while this one waits for the model."""

        def create(self, request: ModelRequest, should_abort: Callable[[], bool]) -> ModelTurn:
            with session_scope() as session:
                now = db_now(session)
                session.execute(
                    update(Run)
                    .where(Run.id == run.id)
                    .values(lease_owner="worker-b", lease_expires_at=now + timedelta(seconds=30))
                )
            takeover.set()
            return ScriptedModelClient(store).create(request, should_abort)

    outcome = make_executor(model=StealingModel()).execute(run.id, "worker-a")
    assert takeover.is_set()
    assert outcome.kind == "lease_lost"
    assert load_run(run.id)[1] == []  # the stale turn was not recorded


# ---------------------------------------------------------------------- reaper


@pytest.fixture
def reap() -> Callable[[], services.ReapReport]:
    enqueue = RecordingEnqueue()

    def run_reaper() -> services.ReapReport:
        return services.reap_stuck_runs(
            get_session_factory(),
            get_settings(),
            RecordingPublisher(),
            enqueue,
            max_recoveries=2,
        )

    return run_reaper


def set_run(run_id: uuid.UUID, **values: Any) -> None:
    with session_scope() as session:
        session.execute(update(Run).where(Run.id == run_id).values(**values))


def test_reaper_requeues_runs_whose_worker_died(reap: Callable[[], services.ReapReport]) -> None:
    run = new_run(unique_goal("orphan"), ["describe_schema"])
    set_run(run.id, status=RunStatus.RUNNING, lease_owner="dead-worker")
    expire_lease(run.id)

    report = reap()
    assert run.id in report.requeued
    requeued, _ = load_run(run.id)
    assert requeued.status == RunStatus.QUEUED
    assert requeued.lease_owner is None
    assert requeued.recoveries == 1


def test_reaper_leaves_live_runs_alone(reap: Callable[[], services.ReapReport]) -> None:
    run = new_run(unique_goal("alive"), ["describe_schema"])
    with session_scope() as session:
        now = db_now(session)
    set_run(
        run.id,
        status=RunStatus.RUNNING,
        lease_owner="live-worker",
        lease_expires_at=now + timedelta(seconds=60),
    )
    report = reap()
    assert run.id not in report.requeued
    assert load_run(run.id)[0].status == RunStatus.RUNNING


def test_reaper_gives_up_on_runs_that_keep_killing_workers(
    reap: Callable[[], services.ReapReport],
) -> None:
    run = new_run(unique_goal("poison"), ["describe_schema"])
    set_run(run.id, status=RunStatus.RUNNING, lease_owner="dead-worker", recoveries=2)
    expire_lease(run.id)
    report = reap()
    assert run.id in report.gave_up
    assert load_run(run.id)[0].error_code == "recovery_limit"


def test_reaper_resends_lost_queue_messages(reap: Callable[[], services.ReapReport]) -> None:
    run = new_run(unique_goal("lost message"), ["describe_schema"])
    with session_scope() as session:
        now = db_now(session)
    set_run(run.id, enqueued_at=now - timedelta(minutes=10))
    report = reap()
    assert run.id in report.requeued
    assert load_run(run.id)[0].recoveries == 0


def test_reaper_fails_runs_past_their_deadline(reap: Callable[[], services.ReapReport]) -> None:
    run = new_run(unique_goal("too late"), ["describe_schema"])
    with session_scope() as session:
        now = db_now(session)
    set_run(run.id, deadline_at=now - timedelta(seconds=1))
    report = reap()
    assert run.id in report.timed_out
    final, _ = load_run(run.id)
    assert final.status == RunStatus.FAILED
    assert final.error_code == "deadline_exceeded"
