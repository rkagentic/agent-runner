"""Process-wide wiring: Redis, the model client and the executor."""

from __future__ import annotations

import logging
from functools import lru_cache

import redis

from agent_runner.agent.executor import RunExecutor
from agent_runner.config import Settings, get_settings
from agent_runner.db import get_readonly_engine, get_session_factory
from agent_runner.events import RedisEventPublisher
from agent_runner.llm.anthropic_client import AnthropicModelClient
from agent_runner.llm.base import ModelClient
from agent_runner.llm.fake import RedisScriptStore, ScriptedModelClient

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_redis() -> redis.Redis:
    return redis.Redis.from_url(get_settings().redis_url)


def build_model_client(settings: Settings) -> ModelClient:
    if settings.model_backend == "fake":
        # Settings validation already refused this outside APP_ENV=dev/test.
        log.warning(
            "MODEL_BACKEND=fake (APP_ENV=%s): runs use a scripted fake, not Claude",
            settings.app_env,
        )
        return ScriptedModelClient(RedisScriptStore(get_redis()))
    return AnthropicModelClient.from_settings(
        timeout=settings.anthropic_timeout_seconds,
        max_retries=settings.anthropic_sdk_max_retries,
    )


@lru_cache(maxsize=1)
def get_executor() -> RunExecutor:
    settings = get_settings()
    return RunExecutor(
        settings=settings,
        session_factory=get_session_factory(),
        model_client=build_model_client(settings),
        events=RedisEventPublisher(get_redis()),
        readonly_engine=get_readonly_engine(),
    )


def reset_runtime() -> None:
    get_executor.cache_clear()
    get_redis.cache_clear()
