"""Tool plumbing: specs, results and the execution context."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from agent_runner.config import Settings


class ToolError(Exception):
    """An expected tool failure; the message is returned to the model as an error result."""


@dataclass(frozen=True)
class ToolResult:
    content: str
    is_error: bool = False

    @classmethod
    def ok(cls, payload: Any) -> ToolResult:
        return cls(content=to_json(payload))

    @classmethod
    def error(cls, message: str, **extra: Any) -> ToolResult:
        return cls(content=to_json({"error": message, **extra}), is_error=True)


@dataclass(frozen=True)
class ToolContext:
    run_id: uuid.UUID
    tool_use_id: str
    settings: Settings
    readonly_engine: Engine
    # Set only for transactional tools: the application session whose transaction also records
    # the tool result, so the side effect and the record commit (or roll back) together.
    session: Session | None = None


Executor = Callable[[Any, ToolContext], ToolResult]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_model: type[BaseModel]
    execute: Executor
    requires_approval: bool = False
    transactional: bool = False

    def definition(self) -> dict[str, Any]:
        """The tool definition sent to Claude.

        Requests are streamed, so each tool opts into eager input streaming; the API then no
        longer validates tool input, and :meth:`parse_input` does it on our side instead.
        """
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": _clean_schema(self.input_model.model_json_schema()),
            "eager_input_streaming": True,
        }

    def parse_input(self, raw: Any) -> BaseModel:
        return self.input_model.model_validate(raw)


def invalid_input_result(raw: Any, error: ValidationError) -> ToolResult:
    """Error result for input that fails schema validation (possibly truncated JSON)."""
    problems = [
        {"loc": ".".join(str(part) for part in item["loc"]), "msg": item["msg"]}
        for item in error.errors(include_url=False)
    ]
    return ToolResult.error("INVALID_INPUT", input=raw, problems=problems)


def to_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)


def _clean_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Drop pydantic's ``title`` keys; they add tokens without telling the model anything."""

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            return {
                key: walk(value)
                for key, value in node.items()
                if not (key == "title" and isinstance(value, str))
            }
        if isinstance(node, list):
            return [walk(item) for item in node]
        return node

    cleaned: dict[str, Any] = walk(schema)
    return cleaned
