"""A scripted stand-in for Claude, for tests and local development only.

It is selected with ``MODEL_BACKEND=fake``, which the settings refuse unless ``APP_ENV`` is
``dev`` or ``test``; runs created that way are labelled ``model_backend: "fake"`` in the API.

A script is a list of turns. Turn *n* answers the request whose transcript holds *n* assistant
messages, so the script position survives worker crashes without any extra state. Each turn
may first raise a list of errors (one per attempt), may sleep, and then returns content:

.. code-block:: json

    [
      {"errors": [529, 429], "content": [{"type": "tool_use", "name": "describe_schema",
                                           "input": {}}]},
      {"delay_seconds": 5, "content": [{"type": "text", "text": "Done."}]}
    ]

Scripts are registered per goal text (``RedisScriptStore.register``); goals without one get
``DEFAULT_SCRIPT``. The fake also imitates the API's conversation check: it remembers a hash of
the prefix that produced each turn together with the turn itself, and rejects a later request
whose replay of them differs, which is how the tests prove the transcript is replayed byte for
byte after a resume.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from collections.abc import Callable
from typing import Any, Protocol, cast

import anthropic
import httpx2
import redis
from anthropic.types.beta import BetaMessage

from agent_runner.llm.anthropic_client import to_turn
from agent_runner.llm.base import ModelCallAbortedError, ModelRequest, ModelTurn

FAKE_MODEL_NAME = "fake-scripted-model"
_API_URL = "https://api.anthropic.invalid/v1/messages"

# The default demo script pauses briefly before each turn so progress can be watched live
# (GET /runs/{id}/events) in local development.
DEFAULT_SCRIPT: list[dict[str, Any]] = [
    {
        "delay_seconds": 0.5,
        "content": [
            {"type": "thinking", "thinking": "Look at the schema first.", "signature": "fake"},
            {"type": "tool_use", "name": "describe_schema", "input": {}},
        ],
    },
    {
        "delay_seconds": 0.5,
        "content": [
            {
                "type": "tool_use",
                "name": "sql_query",
                "input": {
                    "sql": (
                        "SELECT p.name, SUM(oi.quantity * oi.unit_price) AS revenue "
                        "FROM order_items oi JOIN products p ON p.id = oi.product_id "
                        "GROUP BY p.name ORDER BY revenue DESC LIMIT 3"
                    )
                },
            }
        ],
    },
    {
        "delay_seconds": 0.5,
        "content": [
            {
                "type": "text",
                "text": (
                    "[fake model] Scripted answer: the query above lists the three products "
                    "with the most revenue in the fictional sample data."
                ),
            }
        ],
    },
]


class ScriptStore(Protocol):
    def script_for(self, goal: str) -> list[dict[str, Any]] | None: ...

    def next_attempt(self, run_id: uuid.UUID, turn: int) -> int: ...

    def remember_prefix(self, run_id: uuid.UUID, turn: int, digest: str) -> None: ...

    def prefix(self, run_id: uuid.UUID, turn: int) -> str | None: ...


def goal_key(goal: str) -> str:
    return hashlib.sha256(goal.encode()).hexdigest()


class InMemoryScriptStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.scripts: dict[str, list[dict[str, Any]]] = {}
        self.attempts: dict[tuple[uuid.UUID, int], int] = {}
        self.prefixes: dict[tuple[uuid.UUID, int], str] = {}

    def register(self, goal: str, script: list[dict[str, Any]]) -> None:
        self.scripts[goal_key(goal)] = script

    def script_for(self, goal: str) -> list[dict[str, Any]] | None:
        return self.scripts.get(goal_key(goal))

    def next_attempt(self, run_id: uuid.UUID, turn: int) -> int:
        with self._lock:
            self.attempts[(run_id, turn)] = self.attempts.get((run_id, turn), 0) + 1
            return self.attempts[(run_id, turn)]

    def remember_prefix(self, run_id: uuid.UUID, turn: int, digest: str) -> None:
        self.prefixes[(run_id, turn)] = digest

    def prefix(self, run_id: uuid.UUID, turn: int) -> str | None:
        return self.prefixes.get((run_id, turn))


class RedisScriptStore:
    """Shared across worker processes, so attempt counters survive a killed worker."""

    PREFIX = "agent-runner:fake"
    TTL_SECONDS = 86400

    def __init__(self, client: redis.Redis) -> None:
        self._redis = client

    def register(self, goal: str, script: list[dict[str, Any]]) -> None:
        self._redis.set(
            f"{self.PREFIX}:script:{goal_key(goal)}", json.dumps(script), ex=self.TTL_SECONDS
        )

    def script_for(self, goal: str) -> list[dict[str, Any]] | None:
        raw = self._redis.get(f"{self.PREFIX}:script:{goal_key(goal)}")
        return cast(list[dict[str, Any]], json.loads(raw)) if raw else None

    def next_attempt(self, run_id: uuid.UUID, turn: int) -> int:
        key = f"{self.PREFIX}:attempts:{run_id}:{turn}"
        value = int(self._redis.incr(key))
        self._redis.expire(key, self.TTL_SECONDS)
        return value

    def remember_prefix(self, run_id: uuid.UUID, turn: int, digest: str) -> None:
        self._redis.set(f"{self.PREFIX}:prefix:{run_id}:{turn}", digest, ex=self.TTL_SECONDS)

    def prefix(self, run_id: uuid.UUID, turn: int) -> str | None:
        raw = self._redis.get(f"{self.PREFIX}:prefix:{run_id}:{turn}")
        return raw.decode() if isinstance(raw, bytes) else raw


def prefix_digest(request: ModelRequest, messages: list[dict[str, Any]]) -> str:
    """Hash of everything a thinking block is bound to: system, tools and earlier messages."""
    body = json.dumps(
        {"system": request.system, "tools": request.tools, "messages": messages},
        ensure_ascii=False,
    )
    return hashlib.sha256(body.encode()).hexdigest()


_ERROR_CLASSES: dict[int, tuple[type[anthropic.APIStatusError], str]] = {
    400: (anthropic.BadRequestError, "invalid_request_error"),
    401: (anthropic.AuthenticationError, "authentication_error"),
    403: (anthropic.PermissionDeniedError, "permission_error"),
    404: (anthropic.NotFoundError, "not_found_error"),
    429: (anthropic.RateLimitError, "rate_limit_error"),
    500: (anthropic.InternalServerError, "api_error"),
    503: (anthropic.ServiceUnavailableError, "api_error"),
    529: (anthropic.OverloadedError, "overloaded_error"),
}


def make_api_error(spec: int | str) -> anthropic.AnthropicError:
    """A real SDK exception for a status code (or ``"connection"``)."""
    request = httpx2.Request("POST", _API_URL)
    if spec == "connection":
        return anthropic.APIConnectionError(request=request)
    status = int(spec)
    error_class, error_type = _ERROR_CLASSES.get(
        status, (anthropic.InternalServerError, "api_error")
    )
    body = {"type": "error", "error": {"type": error_type, "message": f"fake {status} error"}}
    headers = {"retry-after": "1"} if status == 429 else {}
    response = httpx2.Response(status, request=request, headers=headers, json=body)
    return error_class(f"fake {status} error", response=response, body=body)


class ScriptedModelClient:
    def __init__(
        self,
        store: ScriptStore,
        *,
        sleep: Callable[[float], None] = time.sleep,
        verify_prefix: bool = True,
    ) -> None:
        self._store = store
        self._sleep = sleep
        self._verify_prefix = verify_prefix

    def create(self, request: ModelRequest, should_abort: Callable[[], bool]) -> ModelTurn:
        messages = request.messages
        assistant_positions = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
        turn = len(assistant_positions)
        if self._verify_prefix:
            self._check_prefixes(request, assistant_positions)

        goal = str(messages[0]["content"])
        script = self._store.script_for(goal) or DEFAULT_SCRIPT
        entry = script[turn] if turn < len(script) else _EXHAUSTED
        attempt = self._store.next_attempt(request.run_id, turn)

        self._wait(float(entry.get("delay_seconds", 0)), should_abort)
        errors: list[int | str] = list(entry.get("errors", []))
        if attempt <= len(errors):
            raise make_api_error(errors[attempt - 1])

        content = []
        for index, scripted in enumerate(entry.get("content", [])):
            block = dict(scripted)
            if block.get("type") == "tool_use":
                block.setdefault("id", f"toolu_fake_{turn}_{index}")
                block.setdefault("input", {})
            if block.get("type") == "text":
                block.setdefault("citations", None)
            content.append(block)
        has_tool_use = any(block.get("type") == "tool_use" for block in content)
        stop_reason = entry.get("stop_reason") or ("tool_use" if has_tool_use else "end_turn")
        prompt_chars = len(json.dumps(messages)) + len(request.system)
        message = BetaMessage.model_validate(
            {
                "id": f"msg_fake_{request.run_id.hex[:12]}_{turn}",
                "type": "message",
                "role": "assistant",
                "model": FAKE_MODEL_NAME,
                "content": content,
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "stop_details": entry.get("stop_details"),
                "usage": {
                    "input_tokens": prompt_chars // 4,
                    "output_tokens": max(1, len(json.dumps(content)) // 4),
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                },
            }
        )
        produced = to_turn(message)
        if self._verify_prefix:
            # Bind the turn to everything before it *and* to its own content, the way a thinking
            # signature is bound: a later replay must send both back unchanged.
            replayed = [*messages, {"role": "assistant", "content": produced.content}]
            self._store.remember_prefix(request.run_id, turn, prefix_digest(request, replayed))
        return produced

    def _check_prefixes(self, request: ModelRequest, assistant_positions: list[int]) -> None:
        for turn, position in enumerate(assistant_positions):
            expected = self._store.prefix(request.run_id, turn)
            if expected is None:
                continue
            if prefix_digest(request, request.messages[: position + 1]) != expected:
                request_ = httpx2.Request("POST", _API_URL)
                body = {
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": (
                            f"messages.{position}: this turn or the conversation before it changed "
                            "since it was produced (fake prefix check)"
                        ),
                    },
                }
                raise anthropic.BadRequestError(
                    "fake prefix check failed",
                    response=httpx2.Response(400, request=request_, json=body),
                    body=body,
                )

    def _wait(self, seconds: float, should_abort: Callable[[], bool]) -> None:
        deadline = time.monotonic() + seconds
        while (remaining := deadline - time.monotonic()) > 0:
            if should_abort():
                raise ModelCallAbortedError
            self._sleep(min(0.1, remaining))
        if should_abort():
            raise ModelCallAbortedError


_EXHAUSTED: dict[str, Any] = {
    "content": [{"type": "text", "text": "[fake model] Script exhausted; ending the run."}]
}
