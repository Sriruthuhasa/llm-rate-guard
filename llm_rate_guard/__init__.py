"""llm-rate-guard: RPM/TPM rate limiting and retry with backoff for LLM API calls."""
from .guard import GuardStats, LLMGuard
from .limiter import RateLimiter, RateLimitExceeded, TokenBucket, estimate_tokens
from .retry import GaveUp, RetryableError, RetryPolicy, call_with_retry, is_retryable

__all__ = [
    "GaveUp", "GuardStats", "LLMGuard", "RateLimitExceeded", "RateLimiter",
    "RetryPolicy", "RetryableError", "TokenBucket", "call_with_retry",
    "estimate_tokens", "is_retryable",
]
__version__ = "0.1.0"
