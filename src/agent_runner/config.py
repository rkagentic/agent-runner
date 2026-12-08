"""Runtime configuration, read from environment variables (and an optional ``.env`` file)."""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

AppEnv = Literal["production", "dev", "test"]
ModelBackend = Literal["anthropic", "fake"]
Effort = Literal["low", "medium", "high", "xhigh", "max"]
ThinkingDisplay = Literal["summarized", "omitted"]
RefusalFallbacks = Literal["default", "off"]


class Settings(BaseSettings):
    """All settings have defaults except the two database URLs.

    The ``fake`` model backend exists for local development and tests only; it is rejected
    unless ``APP_ENV`` is ``dev`` or ``test`` so it cannot be switched on by accident in a
    production deployment.
    """

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: AppEnv = "production"
    model_backend: ModelBackend = "anthropic"

    # SQLAlchemy URLs, e.g. postgresql+psycopg://user:password@host:5432/db
    database_url: str
    # Connects as the read-only role the migrations create (role name and password are taken
    # from this URL when the role is created).
    readonly_database_url: str
    redis_url: str = "redis://localhost:6379/0"
    celery_queue: str = "agent-runs"
    celery_visibility_timeout_seconds: int = Field(default=3600, ge=60)

    # Claude request settings, snapshotted onto each run at creation time.
    anthropic_model: str = "claude-opus-5-5"
    anthropic_max_tokens: int = Field(default=64000, ge=1024)
    anthropic_effort: Effort = "high"
    anthropic_thinking_display: ThinkingDisplay = "summarized"
    anthropic_refusal_fallbacks: RefusalFallbacks = "default"
    anthropic_timeout_seconds: float = Field(default=600.0, gt=0)
    # Transient errors are retried by Celery with backoff; SDK-level retries default to off so
    # that every retry is visible on the run. Raise this to add fast in-process retries.
    anthropic_sdk_max_retries: int = Field(default=0, ge=0, le=10)

    # Run limits.
    default_max_steps: int = Field(default=20, ge=1)
    max_steps_limit: int = Field(default=100, ge=1)
    default_run_timeout_seconds: int = Field(default=900, ge=1)
    max_run_timeout_seconds: int = Field(default=86400, ge=1)

    # Leases, heartbeats and recovery.
    lease_seconds: float = Field(default=60.0, gt=0)
    reaper_interval_seconds: float = Field(default=30.0, gt=0)
    queued_stuck_seconds: float = Field(default=120.0, gt=0)
    max_recoveries: int = Field(default=5, ge=0)

    # Backoff for transient model errors (Celery retry).
    model_retry_max: int = Field(default=8, ge=0)
    model_retry_base_seconds: float = Field(default=2.0, gt=0)
    model_retry_cap_seconds: float = Field(default=120.0, gt=0)

    # sql_query tool.
    sql_statement_timeout_ms: int = Field(default=3000, ge=10)
    sql_row_limit: int = Field(default=200, ge=1)
    sql_max_result_bytes: int = Field(default=64_000, ge=1024)

    # http_get tool.
    http_get_allowed_domains: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["example.com"]
    )
    http_get_max_bytes: int = Field(default=100_000, ge=1)
    http_get_timeout_seconds: float = Field(default=10.0, gt=0)
    http_get_allow_http: bool = False
    http_get_allow_private_networks: bool = False

    @field_validator("http_get_allowed_domains", mode="before")
    @classmethod
    def _split_domains(cls, value: object) -> object:
        if isinstance(value, str):
            return [part.strip().lower().rstrip(".") for part in value.split(",") if part.strip()]
        return value

    @model_validator(mode="after")
    def _check(self) -> Settings:
        if self.model_backend == "fake" and self.app_env == "production":
            raise ValueError(
                "MODEL_BACKEND=fake is only allowed with APP_ENV=dev or APP_ENV=test; "
                "it replaces Claude with a scripted stand-in."
            )
        if self.default_max_steps > self.max_steps_limit:
            raise ValueError("DEFAULT_MAX_STEPS must not exceed MAX_STEPS_LIMIT")
        if self.default_run_timeout_seconds > self.max_run_timeout_seconds:
            raise ValueError("DEFAULT_RUN_TIMEOUT_SECONDS must not exceed MAX_RUN_TIMEOUT_SECONDS")
        # Celery retries with a countdown (backoff, or waiting out another worker's lease) stay
        # unacked in Redis while they wait; they must be due before the visibility timeout.
        if self.model_retry_cap_seconds >= self.celery_visibility_timeout_seconds:
            raise ValueError(
                "MODEL_RETRY_CAP_SECONDS must be below CELERY_VISIBILITY_TIMEOUT_SECONDS, "
                "otherwise Redis redelivers countdown tasks before they are due"
            )
        if self.lease_seconds >= self.celery_visibility_timeout_seconds:
            raise ValueError("LEASE_SECONDS must be below CELERY_VISIBILITY_TIMEOUT_SECONDS")
        return self

    @property
    def heartbeat_interval_seconds(self) -> float:
        return max(self.lease_seconds / 4, 0.25)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
