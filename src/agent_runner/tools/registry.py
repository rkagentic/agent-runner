"""The tools a run may be allowed to use."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from agent_runner.tools.base import ToolSpec
from agent_runner.tools.http import HttpGetInput, run_http_get
from agent_runner.tools.sql import (
    DescribeSchemaInput,
    SqlQueryInput,
    run_describe_schema,
    run_sql_query,
)
from agent_runner.tools.tickets import CreateTicketInput, run_create_ticket

TOOLS: dict[str, ToolSpec] = {
    spec.name: spec
    for spec in (
        ToolSpec(
            name="describe_schema",
            description=(
                "List the tables and columns of the read-only sample dataset (schema `sample`), "
                "including table comments. Call this before writing SQL."
            ),
            input_model=DescribeSchemaInput,
            execute=run_describe_schema,
        ),
        ToolSpec(
            name="sql_query",
            description=(
                "Run one read-only PostgreSQL SELECT against the sample dataset (schema "
                "`sample`). Writes, DDL and multiple statements are rejected; results are capped "
                "in rows and bytes and slow queries are cancelled. Prefer aggregates and LIMIT."
            ),
            input_model=SqlQueryInput,
            execute=run_sql_query,
        ),
        ToolSpec(
            name="http_get",
            description=(
                "HTTP GET a text or JSON resource. Only https URLs on the configured domain "
                "allowlist are permitted; the body is truncated past a size cap."
            ),
            input_model=HttpGetInput,
            execute=run_http_get,
        ),
        ToolSpec(
            name="create_ticket",
            description=(
                "Create a support ticket. A human must approve each call before it runs; a "
                "rejection comes back as an error result with the reviewer's reason."
            ),
            input_model=CreateTicketInput,
            execute=run_create_ticket,
            requires_approval=True,
            transactional=True,
        ),
    )
}


class UnknownToolError(ValueError):
    pass


def resolve(names: Iterable[str]) -> list[ToolSpec]:
    """Specs for ``names``, sorted by name so the tool list is identical on every request."""
    specs = []
    for name in sorted(set(names)):
        if name not in TOOLS:
            raise UnknownToolError(f"unknown tool {name!r}; available: {', '.join(sorted(TOOLS))}")
        specs.append(TOOLS[name])
    return specs


def definitions(names: Iterable[str]) -> list[dict[str, Any]]:
    return [spec.definition() for spec in resolve(names)]
