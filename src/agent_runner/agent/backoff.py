"""Exponential backoff with jitter for transient model errors."""

from __future__ import annotations

import random
from collections.abc import Callable


def backoff_delay(
    attempt: int,
    *,
    base: float,
    cap: float,
    retry_after: float | None = None,
    rand: Callable[[], float] = random.random,
) -> float:
    """Seconds to wait before retry number ``attempt`` (0-based).

    "Equal jitter": half of the exponential delay is fixed and half is random, so retries from
    many runs spread out without ever collapsing to an immediate retry. A server-provided
    ``retry-after`` raises the delay (never above ``cap``).
    """
    exponential = min(cap, base * float(2 ** min(max(attempt, 0), 30)))
    delay = exponential / 2 + rand() * exponential / 2
    if retry_after is not None and retry_after > 0:
        delay = max(delay, min(retry_after, cap))
    return delay
