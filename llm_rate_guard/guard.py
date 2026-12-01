"""``LLMGuard``: rate limiting + retries around any LLM client function."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .limiter import RateLimiter, estimate_tokens
from .retry import RetryPolicy, call_with_retry


@dataclass
class GuardStats:
    calls: int = 0
    retries: int = 0
    failures: int = 0
    seconds_waited: float = 0.0
    tokens_used: int = 0
    log: list[dict] = field(default_factory=list)


class LLMGuard:
    """Wrap a function ``call(prompt) -> (text, tokens_used)``.

    Before each call the guard estimates tokens (prompt + ``max_output``),
    waits for RPM/TPM capacity, calls with retry/backoff, then corrects the
    token bucket with the real usage.
    """

    def __init__(
        self,
        call: Callable[[str], tuple[Any, int]],
        rpm: float,
        tpm: float,
        max_output: int = 512,
        policy: Optional[RetryPolicy] = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._call = call
        self.max_output = max_output
        self.policy = policy or RetryPolicy()
        self._sleep = sleep
        self.limiter = RateLimiter(rpm, tpm, clock=clock, sleep=sleep)
        self.stats = GuardStats()

    def __call__(self, prompt: str) -> Any:
        estimate = estimate_tokens(prompt) + self.max_output
        waited = self.limiter.acquire(estimate)
        self.stats.seconds_waited += waited

        def on_retry(attempt: int, err: BaseException, delay: float) -> None:
            self.stats.retries += 1
            self.stats.seconds_waited += delay
            self.stats.log.append({"attempt": attempt, "error": repr(err), "delay": round(delay, 3)})

        try:
            text, used = call_with_retry(lambda: self._call(prompt), self.policy,
                                         sleep=self._sleep, on_retry=on_retry)
        except Exception:
            self.stats.failures += 1
            self.limiter.settle(estimate, 0)  # nothing was used
            raise
        self.limiter.settle(estimate, used)
        self.stats.calls += 1
        self.stats.tokens_used += used
        return text
