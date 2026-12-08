"""SQLAlchemy engines and session factories.

Two engines exist on purpose: the application engine (full access to the ``agent_runner``
schema) and a read-only engine that connects as a separate Postgres role which can only
``SELECT`` from the ``sample`` schema. The ``sql_query`` and ``describe_schema`` tools only ever
see the read-only engine.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from functools import lru_cache

from sqlalchemy import Engine, create_engine, func, select
from sqlalchemy.orm import Session, sessionmaker

from agent_runner.config import get_settings


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    settings = get_settings()
    return create_engine(settings.database_url, pool_pre_ping=True, pool_size=5, max_overflow=5)


@lru_cache(maxsize=1)
def get_readonly_engine() -> Engine:
    settings = get_settings()
    return create_engine(
        settings.readonly_database_url, pool_pre_ping=True, pool_size=2, max_overflow=2
    )


@lru_cache(maxsize=1)
def get_session_factory() -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(), expire_on_commit=False)


@contextmanager
def session_scope(factory: sessionmaker[Session] | None = None) -> Iterator[Session]:
    """A session wrapped in a transaction: commit on success, roll back on error."""
    session = (factory or get_session_factory())()
    try:
        with session.begin():
            yield session
    finally:
        session.close()


def db_now(session: Session) -> datetime:
    """The database clock (transaction start time); all lease arithmetic uses it."""
    return session.execute(select(func.now())).scalar_one()


def reset_engines() -> None:
    """Dispose cached engines (used by tests and after forking)."""
    for cached in (get_engine, get_readonly_engine):
        if cached.cache_info().currsize:
            cached().dispose()
        cached.cache_clear()
    get_session_factory.cache_clear()
