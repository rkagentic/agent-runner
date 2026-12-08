"""The production model client: the official ``anthropic`` SDK, streaming."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import anthropic
from anthropic.types.beta import BetaMessage

from agent_runner.llm.base import (
    MalformedToolInputError,
    ModelCallAbortedError,
    ModelRequest,
    ModelTurn,
)

SERVER_SIDE_FALLBACK_BETA = "server-side-fallback-2026-07-01"


def build_request_params(request: ModelRequest) -> dict[str, Any]:
    """Keyword arguments for ``client.beta.messages.stream``.

    * Adaptive thinking with an explicit effort (Claude Opus 5.5 defaults to ``medium``).
    * Top-level ``cache_control`` caches the growing transcript between steps.
    * With ``refusal_fallbacks="default"``, a policy refusal is retried server-side on the
      model's default fallback chain (beta). Set ``ANTHROPIC_REFUSAL_FALLBACKS=off`` for models
      or platforms that do not support it.
    """
    params: dict[str, Any] = {
        "model": request.model,
        "max_tokens": request.max_tokens,
        "system": request.system,
        "messages": request.messages,
        "thinking": {"type": "adaptive", "display": request.thinking_display},
        "output_config": {"effort": request.effort},
        "cache_control": {"type": "ephemeral"},
    }
    if request.tools:
        params["tools"] = request.tools
    if request.refusal_fallbacks == "default":
        params["fallbacks"] = "default"
        params["betas"] = [SERVER_SIDE_FALLBACK_BETA]
    return params


def to_turn(message: BetaMessage, request_id: str | None = None) -> ModelTurn:
    """Normalise an SDK message into JSON, keeping exactly the fields the API returned."""
    content = [cast(dict[str, Any], block.to_dict(mode="json")) for block in message.content]
    return ModelTurn(
        content=content,
        stop_reason=message.stop_reason,
        usage=cast(dict[str, Any], message.usage.to_dict(mode="json")),
        model=message.model,
        stop_details=(
            cast(dict[str, Any], message.stop_details.to_dict(mode="json"))
            if message.stop_details is not None
            else None
        ),
        request_id=request_id,
    )


class AnthropicModelClient:
    def __init__(self, client: anthropic.Anthropic) -> None:
        self._client = client

    @classmethod
    def from_settings(cls, *, timeout: float, max_retries: int) -> AnthropicModelClient:
        # Credentials come from the environment (ANTHROPIC_API_KEY or an `ant auth login`
        # profile); nothing here reads or stores the key.
        return cls(anthropic.Anthropic(timeout=timeout, max_retries=max_retries))

    def create(self, request: ModelRequest, should_abort: Callable[[], bool]) -> ModelTurn:
        params = build_request_params(request)
        try:
            with self._client.beta.messages.stream(**params) as stream:
                for _event in stream:
                    if should_abort():
                        raise ModelCallAbortedError
                message = stream.get_final_message()
                request_id = stream.request_id
        except ValueError as exc:
            # With eager input streaming the SDK raises ValueError for tool input JSON it cannot
            # parse at all. SDK API errors are not ValueErrors and propagate unchanged.
            raise MalformedToolInputError(str(exc)) from exc
        return to_turn(message, request_id)
