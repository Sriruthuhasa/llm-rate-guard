import random

import pytest

from llm_rate_guard import (
    GaveUp, LLMGuard, RateLimiter, RateLimitExceeded, RetryableError,
    RetryPolicy, TokenBucket, call_with_retry, estimate_tokens, is_retryable,
)


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, s):
        self.sleeps.append(s)
        self.now += s


# ---------- token bucket ----------

def test_bucket_starts_full_and_refills():
    c = FakeClock()
    b = TokenBucket(10, 2, c)
    assert b.wait_time(10) == 0
    b.take(10)
    assert b.wait_time(4) == pytest.approx(2.0)
    c.now += 1
    assert b.level == pytest.approx(2.0)


def test_bucket_never_exceeds_capacity():
    c = FakeClock()
    b = TokenBucket(5, 1, c)
    c.now += 100
    assert b.level == 5


def test_request_bigger_than_capacity_raises():
    b = TokenBucket(5, 1, FakeClock())
    with pytest.raises(RateLimitExceeded):
        b.wait_time(6)


def test_bad_bucket_args():
    with pytest.raises(ValueError):
        TokenBucket(0, 1)


# ---------- rate limiter ----------

def test_rpm_limit_spaces_requests():
    c = FakeClock()
    lim = RateLimiter(rpm=2, tpm=10_000, clock=c, sleep=c.sleep)
    assert lim.acquire(10) == 0
    assert lim.acquire(10) == 0
    waited = lim.acquire(10)  # third request must wait for 1 request = 30 s
    assert waited == pytest.approx(30.0)


def test_tpm_limit_blocks_big_calls():
    c = FakeClock()
    lim = RateLimiter(rpm=1000, tpm=600, clock=c, sleep=c.sleep)  # 10 tokens/s
    lim.acquire(600)
    assert lim.try_acquire(100) is False
    assert lim.acquire(100) == pytest.approx(10.0)


def test_settle_gives_back_unused_tokens():
    c = FakeClock()
    lim = RateLimiter(rpm=1000, tpm=1000, clock=c, sleep=c.sleep)
    lim.acquire(1000)
    lim.settle(estimated=1000, actual=400)
    assert lim.tokens.level == pytest.approx(600)
    assert lim.try_acquire(600) is True


def test_estimate_tokens():
    assert estimate_tokens("") == 1
    assert estimate_tokens("abcd" * 10) == 10


# ---------- retry ----------

def test_retry_succeeds_after_transient_errors():
    c = FakeClock()
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RetryableError("429", status=429)
        return "ok"

    pol = RetryPolicy(jitter="none", base_delay=1)
    assert call_with_retry(flaky, pol, sleep=c.sleep) == "ok"
    assert c.sleeps == [1, 2]


def test_non_retryable_error_is_raised_at_once():
    c = FakeClock()

    def bad():
        raise ValueError("bad request")

    with pytest.raises(ValueError):
        call_with_retry(bad, RetryPolicy(), sleep=c.sleep)
    assert c.sleeps == []


def test_gives_up_after_max_attempts():
    c = FakeClock()

    def always():
        raise TimeoutError("slow")

    with pytest.raises(GaveUp) as e:
        call_with_retry(always, RetryPolicy(max_attempts=3, jitter="none"), sleep=c.sleep)
    assert len(e.value.attempts) == 3
    assert len(c.sleeps) == 2


def test_retry_after_hint_is_honoured():
    c = FakeClock()
    calls = {"n": 0}

    def hinted():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RetryableError("rate limited", status=429, retry_after=7)
        return 1

    call_with_retry(hinted, RetryPolicy(jitter="none", base_delay=1), sleep=c.sleep)
    assert c.sleeps == [7]


def test_total_budget_stops_retries():
    c = FakeClock()

    def always():
        raise RetryableError("503", status=503)

    pol = RetryPolicy(max_attempts=10, base_delay=4, jitter="none", total_budget=10)
    with pytest.raises(GaveUp):
        call_with_retry(always, pol, sleep=c.sleep)
    assert sum(c.sleeps) <= 10


def test_full_jitter_stays_under_cap():
    pol = RetryPolicy(base_delay=1, max_delay=8, rng=random.Random(0))
    for attempt in range(1, 8):
        d = pol.backoff(attempt)
        assert 0 <= d <= min(8, 2 ** (attempt - 1))


def test_is_retryable_reads_status_code():
    class ApiErr(Exception):
        status_code = 529

    class ClientErr(Exception):
        status_code = 400

    assert is_retryable(ApiErr())
    assert not is_retryable(ClientErr())
    assert not is_retryable(RetryableError("x", status=401))


# ---------- guard ----------

def test_guard_end_to_end():
    c = FakeClock()
    calls = {"n": 0}

    def fake_llm(prompt):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RetryableError("overloaded", status=529)
        return f"echo:{prompt}", 50

    g = LLMGuard(fake_llm, rpm=60, tpm=100_000, max_output=100,
                 policy=RetryPolicy(jitter="none", base_delay=1), clock=c, sleep=c.sleep)
    assert g("hi") == "echo:hi"
    assert g("there") == "echo:there"
    assert g.stats.calls == 2
    assert g.stats.retries == 1
    assert g.stats.tokens_used == 100
    assert g.stats.log[0]["delay"] == 1


def test_guard_counts_failures():
    c = FakeClock()

    def down(prompt):
        raise ConnectionError("down")

    g = LLMGuard(down, rpm=60, tpm=10_000, policy=RetryPolicy(max_attempts=2, jitter="none"),
                 clock=c, sleep=c.sleep)
    with pytest.raises(GaveUp):
        g("x")
    assert g.stats.failures == 1
    assert g.limiter.tokens.level == pytest.approx(10_000)
