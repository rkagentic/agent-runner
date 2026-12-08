"""``http_get``: fetch a text resource from an allowlisted domain, with size and time caps."""

from __future__ import annotations

import ipaddress
import socket
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field

from agent_runner.config import Settings
from agent_runner.tools.base import ToolContext, ToolResult

MAX_REDIRECTS = 3
TEXT_TYPES = ("text/", "application/json", "application/xml", "application/xhtml+xml")
TEXT_SUFFIXES = ("+json", "+xml")


class HttpGetInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(
        min_length=1,
        max_length=2048,
        description="Absolute https:// URL on one of the allowed domains.",
    )


class BlockedURLError(ValueError):
    pass


def host_allowed(host: str, allowed_domains: list[str]) -> bool:
    """Exact match or a subdomain of an allowed domain (``api.example.com`` for ``example.com``)."""
    host = host.lower().rstrip(".")
    return any(host == domain or host.endswith("." + domain) for domain in allowed_domains)


def check_url(url: str, settings: Settings) -> None:
    parts = urlsplit(url)
    schemes = {"https", "http"} if settings.http_get_allow_http else {"https"}
    if parts.scheme not in schemes:
        raise BlockedURLError(f"scheme {parts.scheme or '(none)'!r} is not allowed")
    if parts.username or parts.password:
        raise BlockedURLError("credentials in URLs are not allowed")
    host = parts.hostname
    if not host:
        raise BlockedURLError("URL has no host")
    if not host_allowed(host, settings.http_get_allowed_domains):
        allowed = ", ".join(settings.http_get_allowed_domains)
        raise BlockedURLError(f"host {host!r} is not on the allowlist ({allowed})")
    if not settings.http_get_allow_private_networks:
        _reject_private_addresses(host, parts.port or (443 if parts.scheme == "https" else 80))


def _reject_private_addresses(host: str, port: int) -> None:
    try:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise BlockedURLError(f"cannot resolve {host!r}: {exc}") from exc
    for info in infos:
        address = ipaddress.ip_address(info[4][0])
        if not address.is_global:
            raise BlockedURLError(f"host {host!r} resolves to a non-public address ({address})")


def _is_text(content_type: str) -> bool:
    media_type = content_type.split(";", 1)[0].strip().lower()
    return media_type.startswith(TEXT_TYPES) or media_type.endswith(TEXT_SUFFIXES)


def fetch(url: str, settings: Settings, transport: httpx.BaseTransport | None = None) -> ToolResult:
    """Fetch ``url``, following at most ``MAX_REDIRECTS`` redirects, each one re-checked."""
    timeout = httpx.Timeout(settings.http_get_timeout_seconds)
    with httpx.Client(timeout=timeout, follow_redirects=False, transport=transport) as client:
        current = url
        for _ in range(MAX_REDIRECTS + 1):
            try:
                check_url(current, settings)
            except BlockedURLError as exc:
                return ToolResult.error(f"blocked: {exc}", url=current)
            try:
                with client.stream(
                    "GET", current, headers={"Accept": "text/*, application/json"}
                ) as response:
                    if response.is_redirect and "location" in response.headers:
                        current = urljoin(current, response.headers["location"])
                        continue
                    return _read_body(current, response, settings)
            except httpx.TimeoutException:
                return ToolResult.error(
                    f"timed out after {settings.http_get_timeout_seconds} s", url=current
                )
            except httpx.HTTPError as exc:
                return ToolResult.error(f"request failed: {type(exc).__name__}: {exc}", url=current)
        return ToolResult.error(f"more than {MAX_REDIRECTS} redirects", url=current)


def _read_body(url: str, response: httpx.Response, settings: Settings) -> ToolResult:
    content_type = response.headers.get("content-type", "")
    if content_type and not _is_text(content_type):
        return ToolResult.error(
            f"unsupported content type {content_type!r}; only text and JSON are returned",
            url=url,
            status=response.status_code,
        )
    limit = settings.http_get_max_bytes
    chunks: list[bytes] = []
    size = 0
    truncated = False
    for chunk in response.iter_bytes():
        chunks.append(chunk)
        size += len(chunk)
        if size > limit:
            truncated = True
            break
    body = b"".join(chunks)[:limit]
    encoding = response.charset_encoding or "utf-8"
    payload: dict[str, Any] = {
        "url": url,
        "status": response.status_code,
        "content_type": content_type or None,
        "truncated": truncated,
        "body": body.decode(encoding, errors="replace"),
    }
    if truncated:
        payload["note"] = f"body truncated to the first {limit} bytes"
    return ToolResult.ok(payload)


def run_http_get(params: HttpGetInput, ctx: ToolContext) -> ToolResult:
    return fetch(params.url, ctx.settings)
