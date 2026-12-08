"""The interface the agent loop uses to call a model."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class ModelRequest:
    run_id: uuid.UUID
    model: str
    system: str
    tools: list[dict[str, Any]]
    messages: list[dict[str, Any]]
    max_tokens: int
    effort: str
    thinking_display: str
    refusal_fallbacks: str


@dataclass(frozen=True)
class ModelTurn:
    """One model response, normalised to plain JSON for persistence.

    ``content`` holds the response's content blocks exactly as the API returned them (as dicts),
    so they can be replayed verbatim on the next request.
    """

    content: list[dict[str, Any]]
    stop_reason: str | None
    usage: dict[str, Any]
    model: str
    stop_details: dict[str, Any] | None = None
    request_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class ModelCallAbortedError(Exception):
    """The caller asked to stop (cancel, deadline or lost lease) while the call was in flight."""


class MalformedToolInputError(Exception):
    """The streamed tool input could not be parsed at all; the request should be re-issued."""


class ModelClient(Protocol):
    def create(self, request: ModelRequest, should_abort: Callable[[], bool]) -> ModelTurn:
        """Send ``request`` and return the final message.

        Implementations poll ``should_abort`` while the response streams in and raise
        :class:`ModelCallAbortedError` when it returns true. API errors are raised as the
        ``anthropic`` SDK's exception types.
        """
        ...
