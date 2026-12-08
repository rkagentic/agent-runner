import pytest

from agent_runner.agent.backoff import backoff_delay


def test_grows_exponentially_with_equal_jitter() -> None:
    lows = [backoff_delay(n, base=1, cap=100, rand=lambda: 0.0) for n in range(5)]
    highs = [backoff_delay(n, base=1, cap=100, rand=lambda: 1.0) for n in range(5)]
    assert lows == [0.5, 1.0, 2.0, 4.0, 8.0]
    assert highs == [1.0, 2.0, 4.0, 8.0, 16.0]


def test_is_capped() -> None:
    assert backoff_delay(50, base=2, cap=30, rand=lambda: 1.0) == 30
    assert backoff_delay(10_000, base=2, cap=30, rand=lambda: 0.0) == 15


@pytest.mark.parametrize("value", [0.0, 0.3, 0.999])
def test_jitter_stays_within_bounds(value: float) -> None:
    delay = backoff_delay(3, base=1, cap=100, rand=lambda: value)
    assert 4.0 <= delay <= 8.0


def test_retry_after_raises_the_delay_but_not_past_the_cap() -> None:
    assert backoff_delay(0, base=1, cap=60, retry_after=20, rand=lambda: 0.0) == 20
    assert backoff_delay(0, base=1, cap=60, retry_after=600, rand=lambda: 0.0) == 60
    assert backoff_delay(4, base=1, cap=60, retry_after=1, rand=lambda: 1.0) == 16
