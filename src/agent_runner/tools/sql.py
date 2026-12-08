"""``sql_query`` and ``describe_schema``: read-only access to the fictional sample dataset."""

from __future__ import annotations

import threading
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import Connection, text
from sqlalchemy.exc import DBAPIError

from agent_runner.tools.base import ToolContext, ToolError, ToolResult, to_json
from agent_runner.tools.sql_guard import UnsafeSQLError, check_select_only

SAMPLE_SCHEMA = "sample"
QUERY_CANCELED = "57014"  # SQLSTATE for statement_timeout / user cancel


class SqlQueryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sql: str = Field(
        min_length=1,
        max_length=10_000,
        description="One PostgreSQL SELECT statement. Tables live in the `sample` schema.",
    )


class DescribeSchemaInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    table: str | None = Field(
        default=None,
        max_length=63,
        description="Optional table name to describe; omit to list every table.",
    )


def _prepare_read_only(connection: Connection, timeout_ms: int) -> None:
    """Make the current transaction read-only with a statement timeout and fixed search path."""
    connection.execute(text("SET TRANSACTION READ ONLY"))
    # SET LOCAL takes no bind parameters; set_config(..., true) is the parameterised equivalent.
    connection.execute(
        text("SELECT set_config('statement_timeout', :timeout, true)"),
        {"timeout": f"{int(timeout_ms)}ms"},
    )
    connection.execute(text("SELECT set_config('search_path', :path, true)"), {"path": "sample"})


def run_sql_query(params: SqlQueryInput, ctx: ToolContext) -> ToolResult:
    settings = ctx.settings
    try:
        check_select_only(params.sql)
    except UnsafeSQLError as exc:
        return ToolResult.error(f"rejected: {exc}")

    row_limit = settings.sql_row_limit
    timeout_ms = settings.sql_statement_timeout_ms
    with ctx.readonly_engine.connect() as connection:
        canceller = _cancel_timer(connection, (timeout_ms / 1000) * 2 + 1)
        try:
            with connection.begin() as transaction:
                _prepare_read_only(connection, timeout_ms)
                result = connection.execution_options(stream_results=True).execute(text(params.sql))
                if not result.returns_rows:
                    raise ToolError("statement returned no rows")
                columns = list(result.keys())
                fetched = result.fetchmany(row_limit + 1)
                result.close()
                transaction.rollback()
        except DBAPIError as exc:
            if getattr(exc.orig, "sqlstate", None) == QUERY_CANCELED:
                return ToolResult.error(
                    f"query cancelled: exceeded the {timeout_ms} ms statement timeout"
                )
            return ToolResult.error(f"query failed: {_first_line(exc.orig)}")
        finally:
            canceller.cancel()

    truncated = len(fetched) > row_limit
    rows = [list(row) for row in fetched[:row_limit]]
    payload: dict[str, Any] = {
        "columns": columns,
        "rows": rows,
        "row_count": len(rows),
        "truncated": truncated,
    }
    # Keep the result within the byte budget so one query cannot flood the context window.
    while rows and len(to_json(payload).encode()) > settings.sql_max_result_bytes:
        rows.pop()
        payload["row_count"] = len(rows)
        payload["truncated"] = True
    if truncated or payload["truncated"]:
        payload["note"] = (
            f"result truncated to {len(rows)} rows (row cap {row_limit}, "
            f"{settings.sql_max_result_bytes} byte cap); aggregate or add LIMIT for exact answers"
        )
    return ToolResult.ok(payload)


def run_describe_schema(params: DescribeSchemaInput, ctx: ToolContext) -> ToolResult:
    query = text(
        """
        SELECT c.table_name, c.column_name, c.data_type, c.is_nullable,
               obj_description(format('%I.%I', c.table_schema, c.table_name)::regclass, 'pg_class')
                   AS table_comment
        FROM information_schema.columns AS c
        WHERE c.table_schema = :schema
          AND (CAST(:table AS text) IS NULL OR c.table_name = :table)
        ORDER BY c.table_name, c.ordinal_position
        """
    )
    with ctx.readonly_engine.connect() as connection, connection.begin() as transaction:
        _prepare_read_only(connection, ctx.settings.sql_statement_timeout_ms)
        rows = connection.execute(query, {"schema": SAMPLE_SCHEMA, "table": params.table}).all()
        transaction.rollback()

    if not rows:
        if params.table:
            return ToolResult.error(f"no table named {params.table!r} in schema {SAMPLE_SCHEMA}")
        return ToolResult.error(f"schema {SAMPLE_SCHEMA} has no tables")

    tables: dict[str, dict[str, Any]] = {}
    for table_name, column, data_type, nullable, comment in rows:
        entry = tables.setdefault(
            table_name,
            {"table": f"{SAMPLE_SCHEMA}.{table_name}", "comment": comment, "columns": []},
        )
        entry["columns"].append({"name": column, "type": data_type, "nullable": nullable == "YES"})
    return ToolResult.ok({"tables": list(tables.values())})


def _cancel_timer(connection: Connection, seconds: float) -> threading.Timer:
    """Client-side backstop: cancel the backend query if the server-side timeout never fires."""
    driver_connection = connection.connection.driver_connection
    cancel = getattr(driver_connection, "cancel_safe", None)

    def fire() -> None:
        if cancel is not None:
            cancel()

    timer = threading.Timer(seconds, fire)
    timer.daemon = True
    timer.start()
    return timer


def _first_line(error: object) -> str:
    return str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__
