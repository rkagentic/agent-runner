import pytest
from pydantic import ValidationError

from agent_runner.config import Settings

URLS = {
    "database_url": "postgresql+psycopg://u:p@localhost/db",
    "readonly_database_url": "postgresql+psycopg://r:p@localhost/db",
}


def test_fake_backend_is_refused_in_production() -> None:
    with pytest.raises(ValidationError, match="only allowed with APP_ENV=dev or APP_ENV=test"):
        Settings(app_env="production", model_backend="fake", **URLS)  # type: ignore[arg-type]


@pytest.mark.parametrize("env", ["dev", "test"])
def test_fake_backend_is_allowed_in_dev_and_test(env: str) -> None:
    settings = Settings(app_env=env, model_backend="fake", **URLS)  # type: ignore[arg-type]
    assert settings.model_backend == "fake"


def test_defaults_target_claude_opus() -> None:
    settings = Settings(app_env="production", model_backend="anthropic", **URLS)  # type: ignore[arg-type]
    assert settings.anthropic_model == "claude-opus-5-5"
    assert settings.anthropic_refusal_fallbacks == "default"


def test_domain_list_is_parsed_from_a_comma_separated_string() -> None:
    settings = Settings(http_get_allowed_domains=" Example.com, docs.python.org. ,", **URLS)  # type: ignore[arg-type]
    assert settings.http_get_allowed_domains == ["example.com", "docs.python.org"]


def test_retry_cap_must_stay_below_visibility_timeout() -> None:
    with pytest.raises(ValidationError, match="VISIBILITY_TIMEOUT"):
        Settings(model_retry_cap_seconds=3600, celery_visibility_timeout_seconds=600, **URLS)  # type: ignore[arg-type]


def test_lease_must_stay_below_visibility_timeout() -> None:
    with pytest.raises(ValidationError, match="LEASE_SECONDS"):
        Settings(lease_seconds=900, celery_visibility_timeout_seconds=600, **URLS)  # type: ignore[arg-type]
