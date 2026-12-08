from __future__ import annotations

import copy
import uuid
from typing import Any

import anthropic
import pytest

from agent_runner.llm.base import ModelCallAbortedError, ModelRequest
from agent_runner.llm.fake import DEFAULT_SCRIPT, InMemoryScriptStore, ScriptedModelClient


def request(run_id: uuid.UUID, messages: list[dict[str, Any]]) -> ModelRequest:
    return ModelRequest(
        run_id=run_id,
        model="fake",
        system="system",
        tools=[],
        messages=messages,
        max_tokens=1024,
        effort="high",
        thinking_display="summarized",
        refusal_fallbacks="off",
    )


def test_turn_index_comes_from_the_transcript() -> None:
    store = InMemoryScriptStore()
    store.register(
        "goal",
        [
            {"content": [{"type": "tool_use", "name": "describe_schema", "input": {}}]},
            {"content": [{"type": "text", "text": "done"}]},
        ],
    )
    client = ScriptedModelClient(store)
    run_id = uuid.uuid4()
    messages: list[dict[str, Any]] = [{"role": "user", "content": "goal"}]

    first = client.create(request(run_id, messages), lambda: False)
    assert first.stop_reason == "tool_use"
    assert first.content[0]["id"] == "toolu_fake_0_0"

    messages += [
        {"role": "assistant", "content": first.content},
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "toolu_fake_0_0", "content": "{}"}],
        },
    ]
    second = client.create(request(run_id, messages), lambda: False)
    assert second.stop_reason == "end_turn"
    assert second.content[0]["text"] == "done"


def test_errors_are_raised_once_per_attempt() -> None:
    store = InMemoryScriptStore()
    store.register("goal", [{"errors": [529, 429], "content": [{"type": "text", "text": "ok"}]}])
    client = ScriptedModelClient(store)
    run_id = uuid.uuid4()
    messages = [{"role": "user", "content": "goal"}]
    with pytest.raises(anthropic.OverloadedError):
        client.create(request(run_id, messages), lambda: False)
    with pytest.raises(anthropic.RateLimitError):
        client.create(request(run_id, messages), lambda: False)
    assert client.create(request(run_id, messages), lambda: False).stop_reason == "end_turn"


def test_unscripted_goals_use_the_default_demo_script() -> None:
    client = ScriptedModelClient(InMemoryScriptStore())
    turn = client.create(request(uuid.uuid4(), [{"role": "user", "content": "x"}]), lambda: False)
    assert [b["type"] for b in turn.content] == [b["type"] for b in DEFAULT_SCRIPT[0]["content"]]


def test_prefix_check_rejects_an_edited_history() -> None:
    store = InMemoryScriptStore()
    client = ScriptedModelClient(store)
    run_id = uuid.uuid4()
    messages: list[dict[str, Any]] = [{"role": "user", "content": "goal"}]
    first = client.create(request(run_id, messages), lambda: False)
    tool_id = first.content[1]["id"]
    messages += [
        {"role": "assistant", "content": first.content},
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": tool_id, "content": "{}"}],
        },
    ]
    # An unchanged replay is accepted ...
    client.create(request(run_id, messages), lambda: False)

    # ... but editing the turn before it (here: key order of a block) is not.
    edited = copy.deepcopy(messages)
    edited[1]["content"][0] = dict(reversed(list(edited[1]["content"][0].items())))
    with pytest.raises(anthropic.BadRequestError):
        client.create(request(run_id, edited), lambda: False)


def test_delay_honours_should_abort() -> None:
    store = InMemoryScriptStore()
    store.register("goal", [{"delay_seconds": 30, "content": [{"type": "text", "text": "late"}]}])
    client = ScriptedModelClient(store)
    with pytest.raises(ModelCallAbortedError):
        client.create(request(uuid.uuid4(), [{"role": "user", "content": "goal"}]), lambda: True)
