"""Rebuild the Claude ``messages`` array from persisted steps.

The transcript is a pure function of database rows, and it only ever grows: earlier turns are
replayed exactly as stored (thinking blocks and their signatures included), so a run resumed on
another worker sends the same prefix the model saw before.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from agent_runner.models import Step, StepKind, ToolCallStatus

# Before the last ``fallback`` block of a turn (a server-side refusal fallback switched models
# mid-response), only these block types are echoed back; see ``echo_content``.
_ECHO_BEFORE_FALLBACK = frozenset({"text", "fallback"})


class IncompleteTranscriptError(RuntimeError):
    """A tool call in the transcript has no recorded result yet."""


def echo_content(content: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The assistant content to send back for a stored turn.

    Normally the content is echoed unchanged. When a server-side refusal fallback switched
    models part-way through a streamed response, the API requires that ``thinking``,
    ``redacted_thinking`` and ``tool_use`` blocks (and unpaired server tool calls) produced before
    the final ``fallback`` block are left out, with the ``fallback`` block kept in place.
    """
    boundary = max(
        (index for index, block in enumerate(content) if block.get("type") == "fallback"),
        default=None,
    )
    if boundary is None:
        return list(content)

    result_ids = {
        block.get("tool_use_id")
        for block in content[:boundary]
        if str(block.get("type", "")).endswith("_tool_result")
    }
    echoed: list[dict[str, Any]] = []
    for index, block in enumerate(content):
        if index < boundary:
            block_type = block.get("type")
            paired_server_call = block_type == "server_tool_use" and block.get("id") in result_ids
            paired_result = (
                str(block_type).endswith("_tool_result") and block.get("tool_use_id") in result_ids
            )
            if block_type not in _ECHO_BEFORE_FALLBACK and not (
                paired_server_call or paired_result
            ):
                continue
        echoed.append(block)
    return echoed


def tool_use_blocks(content: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The client tool calls of a turn that are live (i.e. part of the echoed content)."""
    return [block for block in echo_content(content) if block.get("type") == "tool_use"]


def final_text(content: Sequence[dict[str, Any]]) -> str:
    return "\n\n".join(
        str(block.get("text", "")) for block in echo_content(content) if block.get("type") == "text"
    ).strip()


def build_messages(goal: str, steps: Sequence[Step]) -> list[dict[str, Any]]:
    """The full ``messages`` array for the next request."""
    calls_by_turn: dict[int, dict[str, Step]] = defaultdict(dict)
    turns: list[Step] = []
    for step in sorted(steps, key=lambda item: item.seq):
        if step.kind == StepKind.MODEL_TURN:
            turns.append(step)
        elif step.turn_seq is not None and step.tool_use_id is not None:
            calls_by_turn[step.turn_seq][step.tool_use_id] = step

    messages: list[dict[str, Any]] = [{"role": "user", "content": goal}]
    for turn in turns:
        content = turn.content or []
        messages.append({"role": "assistant", "content": echo_content(content)})
        if turn.stop_reason != "tool_use":
            continue
        results = []
        for block in tool_use_blocks(content):
            call = calls_by_turn[turn.seq].get(str(block.get("id")))
            if call is None or call.status != ToolCallStatus.COMPLETED:
                raise IncompleteTranscriptError(f"tool call {block.get('id')} has no result yet")
            result: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": call.tool_use_id,
                "content": call.result_content or "",
            }
            if call.is_error:
                result["is_error"] = True
            results.append(result)
        if results:
            messages.append({"role": "user", "content": results})
    return messages
