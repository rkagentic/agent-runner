import uuid
from typing import Any

import pytest

from agent_runner.agent.transcript import (
    IncompleteTranscriptError,
    build_messages,
    echo_content,
    final_text,
    tool_use_blocks,
)
from agent_runner.models import Step, StepKind, ToolCallStatus

RUN_ID = uuid.uuid4()


def turn(seq: int, content: list[dict[str, Any]], stop_reason: str) -> Step:
    return Step(
        run_id=RUN_ID, seq=seq, kind=StepKind.MODEL_TURN, content=content, stop_reason=stop_reason
    )


def call(
    seq: int, turn_seq: int, tool_use_id: str, result: str | None, *, is_error: bool = False
) -> Step:
    return Step(
        run_id=RUN_ID,
        seq=seq,
        kind=StepKind.TOOL_CALL,
        turn_seq=turn_seq,
        tool_use_id=tool_use_id,
        tool_name="sql_query",
        status=ToolCallStatus.COMPLETED if result is not None else ToolCallStatus.PENDING,
        result_content=result,
        is_error=is_error,
    )


THINKING = {"type": "thinking", "thinking": "plan", "signature": "sig-1"}


def test_replays_turns_verbatim_and_orders_results_by_tool_use_block() -> None:
    first: list[dict[str, Any]] = [
        THINKING,
        {"type": "tool_use", "id": "t1", "name": "sql_query", "input": {"sql": "SELECT 1"}},
        {"type": "tool_use", "id": "t2", "name": "sql_query", "input": {"sql": "SELECT 2"}},
    ]
    final = [{"type": "text", "text": "done", "citations": None}]
    steps = [
        turn(1, first, "tool_use"),
        # Stored out of order on purpose: results follow the tool_use block order.
        call(3, 1, "t2", '{"rows":[[2]]}', is_error=True),
        call(2, 1, "t1", '{"rows":[[1]]}'),
        turn(4, final, "end_turn"),
    ]
    messages = build_messages("goal", steps)
    assert messages == [
        {"role": "user", "content": "goal"},
        {"role": "assistant", "content": first},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": '{"rows":[[1]]}'},
                {
                    "type": "tool_result",
                    "tool_use_id": "t2",
                    "content": '{"rows":[[2]]}',
                    "is_error": True,
                },
            ],
        },
        {"role": "assistant", "content": final},
    ]
    # The thinking block (with its signature) goes back unchanged.
    assert messages[1]["content"][0] is THINKING


def test_refuses_to_build_while_a_tool_call_has_no_result() -> None:
    steps = [
        turn(1, [{"type": "tool_use", "id": "t1", "name": "sql_query", "input": {}}], "tool_use"),
        call(2, 1, "t1", None),
    ]
    with pytest.raises(IncompleteTranscriptError):
        build_messages("goal", steps)


def test_pause_turn_is_followed_directly_by_the_next_assistant_turn() -> None:
    steps = [
        turn(1, [{"type": "text", "text": "working"}], "pause_turn"),
        turn(2, [{"type": "text", "text": "done"}], "end_turn"),
    ]
    roles = [message["role"] for message in build_messages("goal", steps)]
    assert roles == ["user", "assistant", "assistant"]


def test_fallback_boundary_drops_thinking_and_tool_use_before_it() -> None:
    content: list[dict[str, Any]] = [
        {"type": "thinking", "thinking": "", "signature": "from-first-model"},
        {"type": "text", "text": "partial"},
        {"type": "tool_use", "id": "dead", "name": "sql_query", "input": {}},
        {"type": "fallback", "from": {"model": "a"}, "to": {"model": "b"}},
        {"type": "thinking", "thinking": "", "signature": "from-fallback"},
        {"type": "tool_use", "id": "live", "name": "sql_query", "input": {}},
    ]
    echoed = echo_content(content)
    assert [block["type"] for block in echoed] == ["text", "fallback", "thinking", "tool_use"]
    assert [block["id"] for block in tool_use_blocks(content)] == ["live"]


def test_content_without_fallback_is_echoed_unchanged() -> None:
    content = [THINKING, {"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
    assert echo_content(content) == content
    assert final_text(content) == "a\n\nb"
