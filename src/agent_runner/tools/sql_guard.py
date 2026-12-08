"""Static checks on model-written SQL, using PostgreSQL's own parser (libpg_query via pglast).

This is one layer of several. Even if a statement slipped through, the ``sql_query`` tool runs
it as a role that can only ``SELECT`` from the ``sample`` schema, inside a ``READ ONLY``
transaction with a ``statement_timeout`` and a client-side cancel timer.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from pglast import ast, parse_sql
from pglast.parser import ParseError

# Functions that are harmless to *read* but would weaken the other guards (changing settings
# such as statement_timeout), run SQL from a string (bypassing this parser check), or touch
# the server outside the sample data.
DENIED_FUNCTIONS = frozenset(
    {
        "set_config",
        "pg_reload_conf",
        "pg_terminate_backend",
        "pg_cancel_backend",
        "pg_notify",
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "pg_stat_file",
        "query_to_xml",
        "query_to_xmlschema",
        "query_to_xml_and_xmlschema",
        "cursor_to_xml",
        "cursor_to_xmlschema",
        "table_to_xml",
        "table_to_xmlschema",
        "table_to_xml_and_xmlschema",
        "schema_to_xml",
        "schema_to_xmlschema",
        "schema_to_xml_and_xmlschema",
        "database_to_xml",
        "database_to_xmlschema",
        "database_to_xml_and_xmlschema",
        "nextval",
        "setval",
    }
)
DENIED_FUNCTION_PREFIXES = ("pg_advisory", "pg_try_advisory", "lo_", "dblink")


class UnsafeSQLError(ValueError):
    """The statement is not a single read-only SELECT."""


def check_select_only(sql: str) -> None:
    """Raise :class:`UnsafeSQLError` unless ``sql`` is exactly one plain SELECT statement."""
    try:
        statements = parse_sql(sql)
    except ParseError as exc:
        raise UnsafeSQLError(f"SQL does not parse: {exc}") from exc

    if len(statements) != 1:
        raise UnsafeSQLError(
            f"exactly one statement is allowed, got {len(statements)}"
            if statements
            else "no SQL statement found"
        )

    statement = statements[0].stmt
    if not isinstance(statement, ast.SelectStmt):
        raise UnsafeSQLError(f"only SELECT statements are allowed, got {type(statement).__name__}")

    for node in _walk(statement):
        if isinstance(node, ast.SelectStmt):
            if node.intoClause is not None:
                raise UnsafeSQLError("SELECT ... INTO is not allowed")
            if node.lockingClause:
                raise UnsafeSQLError("row-locking clauses (FOR UPDATE/SHARE) are not allowed")
        elif isinstance(node, ast.CommonTableExpr):
            if not isinstance(node.ctequery, ast.SelectStmt):
                raise UnsafeSQLError("data-modifying WITH clauses are not allowed")
        elif isinstance(node, ast.FuncCall):
            name = _function_name(node)
            if name in DENIED_FUNCTIONS or name.startswith(DENIED_FUNCTION_PREFIXES):
                raise UnsafeSQLError(f"function {name}() is not allowed")


def _function_name(node: ast.FuncCall) -> str:
    parts = [part.sval or "" for part in node.funcname or () if isinstance(part, ast.String)]
    return parts[-1].lower() if parts else ""


def _walk(node: Any) -> Iterator[Any]:
    """Depth-first walk over every pglast AST node below (and including) ``node``."""
    if isinstance(node, ast.Node):
        yield node
        for attribute in node:
            yield from _walk(getattr(node, attribute))
    elif isinstance(node, tuple | list):
        for item in node:
            yield from _walk(item)
