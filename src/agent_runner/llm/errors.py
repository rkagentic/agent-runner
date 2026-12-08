"""Sort model-call failures into retryable and fatal."""

from __future__ import annotations

from dataclasses import dataclass

import anthropic

from agent_runner.llm.base import MalformedToolInputError

RETRYABLE_STATUS = frozenset({408, 409, 429})
# Error types that can arrive as an SSE ``error`` event in the middle of a 200 response.
RETRYABLE_ERROR_TYPES = frozenset(
    {"overloaded_error", "api_error", "rate_limit_error", "timeout_error"}
)


@dataclass(frozen=True)
class ErrorVerdict:
    retryable: bool
    code: str
    message: str
    retry_after: float | None = None


def classify(exc: BaseException) -> ErrorVerdict:
    if isinstance(exc, MalformedToolInputError):
        return ErrorVerdict(True, "malformed_tool_input", str(exc))
    if isinstance(exc, anthropic.APIConnectionError):  # includes APITimeoutError
        return ErrorVerdict(True, "connection_error", f"{type(exc).__name__}: {exc}")
    if isinstance(exc, anthropic.APIStatusError):
        status = exc.status_code
        message = f"{type(exc).__name__} ({status}): {exc.api_message or exc}"
        should_retry = exc.response.headers.get("x-should-retry")
        if should_retry in ("true", "false"):
            retryable = should_retry == "true"
        else:
            retryable = (
                status in RETRYABLE_STATUS
                or status >= 500
                or (status < 400 and exc.type in RETRYABLE_ERROR_TYPES)
            )
        code = exc.type or f"http_{status}"
        return ErrorVerdict(retryable, code, message, _retry_after(exc.response.headers))
    if isinstance(exc, anthropic.AnthropicError):
        return ErrorVerdict(False, "anthropic_error", f"{type(exc).__name__}: {exc}")
    return ErrorVerdict(False, "model_client_error", f"{type(exc).__name__}: {exc}")


def _retry_after(headers: object) -> float | None:
    getter = getattr(headers, "get", None)
    if getter is None:
        return None
    for name in ("retry-after-ms", "retry-after"):
        raw = getter(name)
        if raw is None:
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        return value / 1000 if name == "retry-after-ms" else value
    return None
