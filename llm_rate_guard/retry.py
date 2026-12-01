"""Retry with exponential backoff and jitter for flaky LLM API calls.

Retries only errors that are worth retrying (rate limits, timeouts, 5xx
server errors), honours a server ``Retry-After`` hint, and gives up after a
fixed number of attempts or a total time budget.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, TypeVar

T = TypeVar("T")

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}


class RetryableError(Exception):
    """An error that is safe to retry. Optionally carries a Retry-After hint."""

    def __init__(self, message: str = "", status: Optional[int] = None,
                 retry_after: Optional[float] = None) -> None:
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


class GaveUp(Exception):
    """Raised when all attempts failed. ``attempts`` lists each error."""

    def __init__(self, attempts: list[BaseException]) -> None:
        super().__init__(f"gave up after {len(attempts)} attempts: {attempts[-1]!r}")
        self.attempts = attempts


def is_retryable(err: BaseException) -> bool:
    if isinstance(err, RetryableError):
        return err.status is None or err.status in RETRYABLE_STATUS
    if isinstance(err, (TimeoutError, ConnectionError)):
        return True
    status = getattr(err, "status_code", None) or getattr(err, "status", None)
    return isinstance(status, int) and status in RETRYABLE_STATUS


@dataclass
class RetryPolicy:
    max_attempts: int = 5
    base_delay: float = 0.5
    max_delay: float = 30.0
    total_budget: float = 120.0
    jitter: str = "full"  # "full", "equal" or "none"
    rng: random.Random = field(default_factory=random.Random)

    def backoff(self, attempt: int) -> float:
        """Delay before retry number ``attempt`` (1 = first retry)."""
        cap = min(self.max_delay, self.base_delay * (2 ** (attempt - 1)))
        if self.jitter == "full":
            return self.rng.uniform(0, cap)
        if self.jitter == "equal":
            return cap / 2 + self.rng.uniform(0, cap / 2)
        return cap


def call_with_retry(
    fn: Callable[[], T],
    policy: Optional[RetryPolicy] = None,
    sleep: Callable[[float], None] = time.sleep,
    on_retry: Optional[Callable[[int, BaseException, float], None]] = None,
) -> T:
    """Run ``fn`` and retry retryable errors according to ``policy``."""
    policy = policy or RetryPolicy()
    errors: list[BaseException] = []
    spent = 0.0
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return fn()
        except Exception as err:  # noqa: BLE001 - we re-raise non-retryable ones
            if not is_retryable(err):
                raise
            errors.append(err)
            if attempt == policy.max_attempts:
                break
            delay = policy.backoff(attempt)
            hint = getattr(err, "retry_after", None)
            if isinstance(hint, (int, float)) and hint > delay:
                delay = min(float(hint), policy.max_delay)
            if spent + delay > policy.total_budget:
                break
            if on_retry:
                on_retry(attempt, err, delay)
            sleep(delay)
            spent += delay
    raise GaveUp(errors)
