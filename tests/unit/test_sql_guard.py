import pytest

from agent_runner.tools.sql_guard import UnsafeSQLError, check_select_only


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1",
        "select count(*) from customers where country = 'Japan'",
        "WITH t AS (SELECT id FROM orders) SELECT count(*) FROM t",
        "SELECT 1 UNION ALL SELECT 2",
        "VALUES (1), (2)",
        "SELECT pg_sleep(0.1)",
        "SELECT 1;",
        "-- comment\nSELECT 1",
    ],
)
def test_allows_single_read_only_select(sql: str) -> None:
    check_select_only(sql)


@pytest.mark.parametrize(
    ("sql", "reason"),
    [
        ("INSERT INTO customers VALUES (1)", "only SELECT"),
        ("UPDATE customers SET name = 'x'", "only SELECT"),
        ("DELETE FROM customers", "only SELECT"),
        ("DROP TABLE customers", "only SELECT"),
        ("CREATE TABLE t (id int)", "only SELECT"),
        ("ALTER TABLE customers ADD COLUMN x int", "only SELECT"),
        ("TRUNCATE customers", "only SELECT"),
        ("GRANT ALL ON customers TO public", "only SELECT"),
        ("SET statement_timeout = 0", "only SELECT"),
        ("COPY customers TO STDOUT", "only SELECT"),
        ("EXPLAIN ANALYZE DELETE FROM customers", "only SELECT"),
        ("SELECT 1; SELECT 2", "exactly one statement"),
        ("SELECT 1; DROP TABLE customers", "exactly one statement"),
        ("", "no SQL statement"),
        ("-- nothing", "no SQL statement"),
        ("SELEC 1", "does not parse"),
        ("SELECT * INTO copy FROM customers", "INTO"),
        ("SELECT * FROM customers FOR UPDATE", "row-locking"),
        ("WITH gone AS (DELETE FROM orders RETURNING *) SELECT * FROM gone", "data-modifying"),
        ("SELECT set_config('statement_timeout', '0', true)", "set_config"),
        ("SELECT pg_catalog.set_config('statement_timeout', '0', false)", "set_config"),
        ("SELECT query_to_xml('delete from orders', true, true, '')", "query_to_xml"),
        ("SELECT pg_advisory_lock(1)", "pg_advisory_lock"),
        ("SELECT nextval('seq')", "nextval"),
        ("SELECT * FROM orders WHERE id IN (SELECT lo_import('/etc/passwd'))", "lo_import"),
    ],
)
def test_rejects_everything_else(sql: str, reason: str) -> None:
    with pytest.raises(UnsafeSQLError, match=reason):
        check_select_only(sql)
