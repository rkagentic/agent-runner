"""Test configuration.

Settings are read from the environment once, so this module sets the test environment before
anything from ``agent_runner`` is imported. Integration tests need PostgreSQL and Redis; by
default they use the docker compose services on localhost (ports 5442 and 6390) and create a
separate ``agent_runner_test`` database. They are skipped when those are unreachable, unless
``REQUIRE_SERVICES=1`` (as in CI), which turns the skip into a failure.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

TEST_DATABASE_URL = os.environ.setdefault(
    "TEST_DATABASE_URL",
    "postgresql+psycopg://agent_runner:agent_runner_dev@localhost:5442/agent_runner_test",
)
TEST_READONLY_DATABASE_URL = os.environ.setdefault(
    "TEST_READONLY_DATABASE_URL",
    "postgresql+psycopg://agent_runner_readonly_test:readonly_test@localhost:5442/agent_runner_test",
)
TEST_REDIS_URL = os.environ.setdefault("TEST_REDIS_URL", "redis://localhost:6390/15")

os.environ.update(
    {
        "APP_ENV": "test",
        "MODEL_BACKEND": "fake",
        "DATABASE_URL": TEST_DATABASE_URL,
        "READONLY_DATABASE_URL": TEST_READONLY_DATABASE_URL,
        "REDIS_URL": TEST_REDIS_URL,
        "CELERY_QUEUE": "agent-runs-test",
        "CELERY_VISIBILITY_TIMEOUT_SECONDS": "60",
        "LEASE_SECONDS": "3",
        "REAPER_INTERVAL_SECONDS": "1",
        "QUEUED_STUCK_SECONDS": "5",
        "MAX_RECOVERIES": "5",
        "MODEL_RETRY_BASE_SECONDS": "0.2",
        "MODEL_RETRY_CAP_SECONDS": "1",
        "MODEL_RETRY_MAX": "3",
        "SQL_STATEMENT_TIMEOUT_MS": "1000",
        "SQL_ROW_LIMIT": "50",
        "HTTP_GET_ALLOWED_DOMAINS": "example.com",
    }
)

ROOT = Path(__file__).resolve().parents[1]


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        if "tests/integration" in str(item.path).replace(os.sep, "/"):
            item.add_marker(pytest.mark.integration)


@pytest.fixture(scope="session")
def database() -> Iterator[None]:
    """A freshly created and migrated test database (and a reachable Redis)."""
    import redis
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import create_engine, text
    from sqlalchemy.engine import make_url

    from agent_runner.db import reset_engines

    url = make_url(TEST_DATABASE_URL)
    name = url.database
    assert name, "TEST_DATABASE_URL needs a database name"
    assert name.endswith("_test"), "refusing to recreate a database not named *_test"
    try:
        admin = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
        with admin.connect() as connection:
            connection.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
            connection.execute(text(f'CREATE DATABASE "{name}"'))
        admin.dispose()
        test_redis = redis.Redis.from_url(TEST_REDIS_URL)
        test_redis.ping()
        if test_redis.connection_pool.connection_kwargs.get("db", 0) != 0:
            test_redis.flushdb()  # stale queue messages and fake-model state from earlier runs
    except Exception as exc:  # noqa: BLE001 - any failure here means "services unavailable"
        message = f"PostgreSQL/Redis not available for integration tests: {exc}"
        if os.environ.get("REQUIRE_SERVICES") == "1":
            pytest.fail(message)
        pytest.skip(message)

    command.upgrade(Config(str(ROOT / "alembic.ini")), "head")
    reset_engines()
    yield
    reset_engines()
