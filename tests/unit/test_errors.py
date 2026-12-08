import anthropic
import httpx2
import pytest

from agent_runner.llm.base import MalformedToolInputError
from agent_runner.llm.errors import classify
from agent_runner.llm.fake import make_api_error


@pytest.mark.parametrize(
    ("spec", "retryable"),
    [
        (429, True),
        (529, True),
        (500, True),
        (503, True),
        ("connection", True),
        (400, False),
        (401, False),
        (403, False),
        (404, False),
    ],
)
def test_classifies_status_codes(spec: int | str, retryable: bool) -> None:
    assert classify(make_api_error(spec)).retryable is retryable


def test_rate_limit_carries_retry_after() -> None:
    verdict = classify(make_api_error(429))
    assert verdict.retry_after == 1.0
    assert verdict.code == "rate_limit_error"


def test_overloaded_error_inside_a_stream_is_retryable() -> None:
    # Mid-stream SSE errors arrive with the 200 status of the stream response.
    request = httpx2.Request("POST", "https://api.anthropic.invalid/v1/messages")
    body = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    error = anthropic.APIStatusError(
        "Overloaded", response=httpx2.Response(200, request=request), body=body
    )
    assert classify(error).retryable


def test_should_retry_header_wins() -> None:
    request = httpx2.Request("POST", "https://api.anthropic.invalid/v1/messages")
    response = httpx2.Response(500, request=request, headers={"x-should-retry": "false"})
    error = anthropic.InternalServerError("boom", response=response, body=None)
    assert not classify(error).retryable


def test_malformed_tool_json_is_retried_and_other_errors_are_not() -> None:
    assert classify(MalformedToolInputError("bad json")).retryable
    assert not classify(RuntimeError("bug")).retryable
