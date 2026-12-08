"""The production client, driven through the real ``anthropic`` SDK against a mocked transport.

No network: httpx2's MockTransport answers with recorded-shape SSE streams, so these tests check
the request we build and how a streamed response is parsed, without calling the API.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import anthropic
import httpx2
import pytest

from agent_runner.llm.anthropic_client import SERVER_SIDE_FALLBACK_BETA, AnthropicModelClient
from agent_runner.llm.base import (
    MalformedToolInputError,
    ModelCallAbortedError,
    ModelRequest,
)
from agent_runner.llm.errors import classify
from agent_runner.tools.registry import definitions


def sse(*events: dict[str, Any]) -> bytes:
    return "".join(
        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
    ).encode()


MESSAGE_START = {
    "type": "message_start",
    "message": {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {
            "input_tokens": 120,
            "output_tokens": 1,
            "cache_creation_input_tokens": 100,
            "cache_read_input_tokens": 0,
        },
    },
}


def tool_use_stream(partial_json: str) -> bytes:
    return sse(
        MESSAGE_START,
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "Count the customers."},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "signature_delta", "signature": "c2lnbmF0dXJl"},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "tool_use",
                "id": "toolu_01",
                "name": "sql_query",
                "input": {},
            },
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": partial_json},
        },
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
            "usage": {"output_tokens": 57},
        },
        {"type": "message_stop"},
    )


class Recorder:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self.body = body
        self.status = status
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return httpx2.Response(
            self.status, content=self.body, headers={"content-type": "text/event-stream"}
        )


def client_for(recorder: Recorder) -> AnthropicModelClient:
    sdk = anthropic.Anthropic(
        api_key="test-key-not-real",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(recorder)),
    )
    return AnthropicModelClient(sdk)


def request(fallbacks: str = "default") -> ModelRequest:
    return ModelRequest(
        run_id=uuid.uuid4(),
        model="claude-opus-5-5",
        system="system prompt",
        tools=definitions(["sql_query"]),
        messages=[{"role": "user", "content": "How many customers?"}],
        max_tokens=64000,
        effort="high",
        thinking_display="summarized",
        refusal_fallbacks=fallbacks,
    )


def test_request_shape() -> None:
    recorder = Recorder(tool_use_stream('{"sql": "SELECT count(*) FROM customers"}'))
    client_for(recorder).create(request(), lambda: False)

    sent = recorder.requests[0]
    body = json.loads(sent.content)
    assert sent.url.path == "/v1/messages"
    assert body["model"] == "claude-opus-5-5"
    assert body["stream"] is True
    assert body["max_tokens"] == 64000
    assert body["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert body["output_config"] == {"effort": "high"}
    assert body["cache_control"] == {"type": "ephemeral"}
    assert body["fallbacks"] == "default"
    assert body["tools"][0]["eager_input_streaming"] is True
    assert "temperature" not in body
    assert SERVER_SIDE_FALLBACK_BETA in sent.headers["anthropic-beta"]


def test_fallbacks_can_be_turned_off() -> None:
    recorder = Recorder(tool_use_stream('{"sql": "SELECT 1"}'))
    client_for(recorder).create(request(fallbacks="off"), lambda: False)
    sent = recorder.requests[0]
    assert "fallbacks" not in json.loads(sent.content)
    assert "anthropic-beta" not in sent.headers


def test_streamed_turn_is_normalised_for_replay() -> None:
    recorder = Recorder(tool_use_stream('{"sql": "SELECT count(*) FROM customers"}'))
    turn = client_for(recorder).create(request(), lambda: False)

    assert turn.stop_reason == "tool_use"
    assert turn.model == "claude-opus-5-5"
    assert turn.usage["output_tokens"] == 57
    assert turn.usage["cache_creation_input_tokens"] == 100
    thinking, tool_use = turn.content
    assert thinking == {
        "type": "thinking",
        "thinking": "Count the customers.",
        "signature": "c2lnbmF0dXJl",
    }
    assert tool_use == {
        "type": "tool_use",
        "id": "toolu_01",
        "name": "sql_query",
        "input": {"sql": "SELECT count(*) FROM customers"},
    }
    json.dumps(turn.content)  # plain JSON, ready for the database


def test_unparseable_tool_json_is_reported_for_a_retry() -> None:
    recorder = Recorder(tool_use_stream('{"sql": ]'))
    with pytest.raises(MalformedToolInputError):
        client_for(recorder).create(request(), lambda: False)


def test_should_abort_stops_the_stream() -> None:
    recorder = Recorder(tool_use_stream('{"sql": "SELECT 1"}'))
    with pytest.raises(ModelCallAbortedError):
        client_for(recorder).create(request(), lambda: True)


def test_overloaded_error_event_mid_stream_is_retryable() -> None:
    body = sse(
        MESSAGE_START,
        {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
    )
    recorder = Recorder(body)
    with pytest.raises(anthropic.APIStatusError) as excinfo:
        client_for(recorder).create(request(), lambda: False)
    assert classify(excinfo.value).retryable


@pytest.mark.parametrize(("status", "retryable"), [(529, True), (429, True), (400, False)])
def test_http_errors_surface_as_sdk_exceptions(status: int, retryable: bool) -> None:
    error_type = {529: "overloaded_error", 429: "rate_limit_error", 400: "invalid_request_error"}
    body = json.dumps(
        {"type": "error", "error": {"type": error_type[status], "message": "nope"}}
    ).encode()
    recorder = Recorder(body, status=status)
    with pytest.raises(anthropic.APIStatusError) as excinfo:
        client_for(recorder).create(request(), lambda: False)
    assert excinfo.value.status_code == status
    assert classify(excinfo.value).retryable is retryable
