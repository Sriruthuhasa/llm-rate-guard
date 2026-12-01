"""Token-bucket rate limiting for LLM API calls.

LLM providers limit both requests per minute (RPM) and tokens per minute
(TPM). ``RateLimiter`` keeps one token bucket for each and tells the caller
how long to wait before a call that needs ``n`` tokens may go out.

The clock and the sleep function are injectable, so tests run instantly and
deterministically.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable


class RateLimitExceeded(Exception):
    """Raised when a single request can never fit in the bucket."""


@dataclass
class TokenBucket:
    """A classic token bucket.

    capacity: the most units the bucket can hold (the burst size).
    refill_per_sec: how many units come back each second.
    """

    capacity: float
    refill_per_sec: float
    clock: Callable[[], float] = time.monotonic
    _level: float = field(init=False)
    _last: float = field(init=False)

    def __post_init__(self) -> None:
        if self.capacity <= 0 or self.refill_per_sec <= 0:
            raise ValueError("capacity and refill_per_sec must be > 0")
        self._level = float(self.capacity)
        self._last = self.clock()

    def _refill(self) -> None:
        now = self.clock()
        elapsed = max(0.0, now - self._last)
        self._level = min(self.capacity, self._level + elapsed * self.refill_per_sec)
        self._last = now

    @property
    def level(self) -> float:
        self._refill()
        return self._level

    def wait_time(self, amount: float) -> float:
        """Seconds until ``amount`` units are available (0 if available now)."""
        if amount > self.capacity:
            raise RateLimitExceeded(
                f"request needs {amount} units but bucket capacity is {self.capacity}"
            )
        self._refill()
        missing = amount - self._level
        return 0.0 if missing <= 0 else missing / self.refill_per_sec

    def take(self, amount: float) -> None:
        """Remove ``amount`` units. Call only after ``wait_time`` returned 0."""
        self._refill()
        self._level -= amount

    def give_back(self, amount: float) -> None:
        """Return unused units (e.g. the real token count was lower than the estimate)."""
        self._refill()
        self._level = min(self.capacity, self._level + amount)


class RateLimiter:
    """Combined requests-per-minute and tokens-per-minute limiter.

    >>> lim = RateLimiter(rpm=60, tpm=10_000)
    >>> lim.acquire(tokens=500)   # blocks only if a limit would be broken
    0.0
    """

    def __init__(
        self,
        rpm: float,
        tpm: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.requests = TokenBucket(rpm, rpm / 60.0, clock)
        self.tokens = TokenBucket(tpm, tpm / 60.0, clock)
        self._sleep = sleep
        self._lock = threading.Lock()

    def wait_time(self, tokens: int) -> float:
        return max(self.requests.wait_time(1), self.tokens.wait_time(tokens))

    def try_acquire(self, tokens: int) -> bool:
        """Take capacity now if possible; never sleeps."""
        with self._lock:
            if self.wait_time(tokens) > 0:
                return False
            self.requests.take(1)
            self.tokens.take(tokens)
            return True

    def acquire(self, tokens: int) -> float:
        """Sleep until the call fits, take capacity, and return seconds waited."""
        waited = 0.0
        with self._lock:
            while True:
                w = self.wait_time(tokens)
                if w <= 0:
                    break
                self._sleep(w)
                waited += w
            self.requests.take(1)
            self.tokens.take(tokens)
        return waited

    def settle(self, estimated: int, actual: int) -> None:
        """Correct the token bucket once the real usage is known."""
        with self._lock:
            diff = estimated - actual
            if diff > 0:
                self.tokens.give_back(diff)
            elif diff < 0:
                self.tokens.take(-diff)


def estimate_tokens(text: str) -> int:
    """Rough token estimate (about 4 characters per token, at least 1)."""
    return max(1, (len(text) + 3) // 4)
