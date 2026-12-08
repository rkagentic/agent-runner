"""Progress events over Redis pub/sub.

Events are a live view only. The database is the source of truth: a subscriber that misses
events (or connects late) gets a full snapshot from ``GET /runs/{id}`` or the first SSE event.
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any, Protocol

import redis

log = logging.getLogger(__name__)

CHANNEL_PREFIX = "agent-runner:runs:"


def channel(run_id: uuid.UUID | str) -> str:
    return f"{CHANNEL_PREFIX}{run_id}"


class EventPublisher(Protocol):
    def publish(self, run_id: uuid.UUID, event: dict[str, Any]) -> None: ...


class RedisEventPublisher:
    def __init__(self, client: redis.Redis) -> None:
        self._redis = client

    def publish(self, run_id: uuid.UUID, event: dict[str, Any]) -> None:
        try:
            self._redis.publish(channel(run_id), json.dumps(event, default=str))
        except redis.RedisError:
            # Never fail a run because the live feed is down.
            log.warning("could not publish %s event for run %s", event.get("type"), run_id)


class NullPublisher:
    def publish(self, run_id: uuid.UUID, event: dict[str, Any]) -> None:
        return None
