"""SQL guardrails against the real read-only role and the seeded (fictional) sample schema."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from agent_runner.config import Settings, get_settings
from agent_runner.db import get_readonly_engine
from agent_runner.tools import sql
from agent_runner.tools.base import ToolContext, ToolResult
from agent_runner.tools.sql import DescribeSchemaInput, SqlQueryInput

pytestmark = pytest.mark.usefixtures("database")


def context(settings: Settings | None = None) -> ToolContext:
    return ToolContext(
        run_id=uuid.uuid4(),
        tool_use_id="toolu_test",
        settings=settings or get_settings(),
        readonly_engine=get_readonly_engine(),
    )


def query(statement: str, settings: Settings | None = None) -> ToolResult:
    return sql.run_sql_query(SqlQueryInput(sql=statement), context(settings))


def payload(result: ToolResult) -> dict[str, Any]:
    data = json.loads(result.content)
    assert isinstance(data, dict)
    return data


def test_select_returns_columns_and_rows() -> None:
    result = query("SELECT count(*) AS customers FROM customers")
    assert not result.is_error
    body = payload(result)
    assert body["columns"] == ["customers"]
    assert body["rows"] == [[60]]
    assert body["truncated"] is False


@pytest.mark.parametrize(
    "statement",
    [
        "INSERT INTO customers (id, name) VALUES (999, 'x')",
        "UPDATE products SET price = 0",
        "DELETE FROM orders",
        "DROP TABLE customers",
        "CREATE TABLE t (id int)",
        "TRUNCATE orders",
        "SELECT 1; DELETE FROM orders",
        "SELECT * FROM customers FOR UPDATE",
        "SELECT * INTO copy_of_customers FROM customers",
        "WITH gone AS (DELETE FROM orders RETURNING id) SELECT count(*) FROM gone",
        "SELECT set_config('default_transaction_read_only', 'off', false)",
        "COPY customers TO STDOUT",
    ],
)
def test_non_select_statements_are_rejected_before_reaching_postgres(statement: str) -> None:
    result = query(statement)
    assert result.is_error
    assert "rejected" in result.content


def test_slow_queries_hit_the_statement_timeout() -> None:
    started = time.monotonic()
    result = query("SELECT pg_sleep(10)")
    elapsed = time.monotonic() - started
    assert result.is_error
    assert "statement timeout" in result.content
    assert elapsed < 5  # SQL_STATEMENT_TIMEOUT_MS=1000 in tests


def test_rows_are_capped() -> None:
    result = query("SELECT * FROM order_items ORDER BY id")
    body = payload(result)
    assert not result.is_error
    assert body["row_count"] == get_settings().sql_row_limit == 50
    assert body["truncated"] is True
    assert "truncated" in body["note"]


def test_result_size_is_capped() -> None:
    settings = get_settings().model_copy(update={"sql_max_result_bytes": 2000})
    result = query("SELECT id, name, email FROM customers ORDER BY id", settings)
    body = payload(result)
    assert len(result.content.encode()) <= 2400  # cap plus the note
    assert 0 < body["row_count"] < 50
    assert body["truncated"] is True


def test_postgres_errors_are_reported_to_the_model() -> None:
    result = query("SELECT no_such_column FROM customers")
    assert result.is_error
    assert "no_such_column" in result.content


def test_later_layers_hold_even_if_the_parser_check_is_bypassed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sql, "check_select_only", lambda _sql: None)
    # Results are read through a server-side cursor, which only accepts a query ...
    insert = query(
        "INSERT INTO customers (id, name, email, country, signup_date) "
        "VALUES (999, 'x', 'x@example.com', 'NZ', current_date) RETURNING id"
    )
    assert insert.is_error
    # ... and a SELECT with a side effect fails in the READ ONLY transaction.
    side_effect = query("SELECT lo_create(0)")
    assert side_effect.is_error
    assert "read-only transaction" in side_effect.content
    assert payload(query("SELECT count(*) FROM customers"))["rows"] == [[60]]


@pytest.mark.parametrize(
    "statement",
    [
        "INSERT INTO sample.customers (id, name, email, country, signup_date) "
        "VALUES (999, 'x', 'x@example.com', 'NZ', current_date)",
        "CREATE TABLE sample.t (id int)",
        "SELECT count(*) FROM public.runs",
        "SELECT count(*) FROM public.tickets",
    ],
)
def test_the_read_only_role_has_no_write_privileges(statement: str) -> None:
    """Even with read-only transactions switched off for the session, the role itself cannot
    write, create objects, or read the application's own tables."""
    engine = get_readonly_engine().execution_options(isolation_level="AUTOCOMMIT")
    with engine.connect() as connection:
        connection.exec_driver_sql("SET default_transaction_read_only = off")
        with pytest.raises(DBAPIError) as excinfo:
            connection.exec_driver_sql(statement)
        connection.exec_driver_sql("RESET default_transaction_read_only")
    assert "permission denied" in str(excinfo.value)


def test_read_only_role_defaults() -> None:
    with get_readonly_engine().connect() as connection:
        settings = {
            name: connection.execute(text(f"SHOW {name}")).scalar_one()
            for name in ("default_transaction_read_only", "statement_timeout", "search_path")
        }
        is_super = connection.execute(
            text("SELECT rolsuper FROM pg_roles WHERE rolname = current_user")
        ).scalar_one()
    assert settings == {
        "default_transaction_read_only": "on",
        "statement_timeout": "10s",
        "search_path": "sample",
    }
    assert is_super is False


def test_describe_schema_lists_the_fictional_sample_tables() -> None:
    result = sql.run_describe_schema(DescribeSchemaInput(), context())
    tables = {table["table"]: table for table in payload(result)["tables"]}
    assert set(tables) == {
        "sample.customers",
        "sample.products",
        "sample.orders",
        "sample.order_items",
    }
    assert all("fictional" in (table["comment"] or "").lower() for table in tables.values())

    one = sql.run_describe_schema(DescribeSchemaInput(table="orders"), context())
    assert [t["table"] for t in payload(one)["tables"]] == ["sample.orders"]
    missing = sql.run_describe_schema(DescribeSchemaInput(table="runs"), context())
    assert missing.is_error
