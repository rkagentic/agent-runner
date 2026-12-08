import httpx
import pytest

from agent_runner.config import Settings
from agent_runner.tools.http import BlockedURLError, check_url, fetch, host_allowed

URLS = {
    "database_url": "postgresql+psycopg://u:p@localhost/db",
    "readonly_database_url": "postgresql+psycopg://r:p@localhost/db",
}


def settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "http_get_allowed_domains": "example.com",
        "http_get_allow_private_networks": True,  # MockTransport: skip DNS resolution
        "http_get_max_bytes": 100,
        **URLS,
        **overrides,
    }
    return Settings(**values)  # type: ignore[arg-type]


def transport(routes: dict[str, httpx.Response]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        return routes.get(str(request.url), httpx.Response(404, text="missing"))

    return httpx.MockTransport(handler)


@pytest.mark.parametrize(
    ("host", "allowed"),
    [
        ("example.com", True),
        ("api.example.com", True),
        ("EXAMPLE.COM.", True),
        ("example.com.evil.net", False),
        ("notexample.com", False),
    ],
)
def test_host_allowlist(host: str, allowed: bool) -> None:
    assert host_allowed(host, ["example.com"]) is allowed


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com/",  # https only by default
        "ftp://example.com/",
        "https://user:pw@example.com/",
        "https://evil.net/",
        "https:///nohost",
    ],
)
def test_blocked_urls(url: str) -> None:
    with pytest.raises(BlockedURLError):
        check_url(url, settings())


def test_private_addresses_are_blocked_by_default() -> None:
    strict = settings(http_get_allowed_domains="localhost", http_get_allow_private_networks=False)
    with pytest.raises(BlockedURLError, match="non-public address"):
        check_url("https://localhost/", strict)


def test_fetches_text_and_truncates_at_the_size_cap() -> None:
    body = "x" * 250
    result = fetch(
        "https://example.com/page",
        settings(),
        transport({"https://example.com/page": httpx.Response(200, text=body)}),
    )
    assert not result.is_error
    assert '"truncated":true' in result.content
    assert "x" * 100 in result.content
    assert "x" * 101 not in result.content


def test_redirects_are_rechecked_against_the_allowlist() -> None:
    routes = {
        "https://example.com/a": httpx.Response(302, headers={"location": "https://evil.net/x"}),
    }
    result = fetch("https://example.com/a", settings(), transport(routes))
    assert result.is_error
    assert "evil.net" in result.content


def test_allowed_redirect_is_followed() -> None:
    routes = {
        "https://example.com/a": httpx.Response(301, headers={"location": "/b"}),
        "https://example.com/b": httpx.Response(200, json={"ok": True}),
    }
    result = fetch("https://example.com/a", settings(), transport(routes))
    assert not result.is_error
    assert '"status":200' in result.content


def test_binary_content_is_refused() -> None:
    routes = {
        "https://example.com/img": httpx.Response(
            200, content=b"\x89PNG", headers={"content-type": "image/png"}
        )
    }
    result = fetch("https://example.com/img", settings(), transport(routes))
    assert result.is_error
    assert "unsupported content type" in result.content


def test_timeouts_become_error_results() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    result = fetch("https://example.com/slow", settings(), httpx.MockTransport(handler))
    assert result.is_error
    assert "timed out" in result.content
