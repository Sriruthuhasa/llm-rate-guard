# llm-rate-guard

Keep LLM API calls inside provider limits and survive overload errors.

LLM providers limit **requests per minute (RPM)** and **tokens per minute (TPM)**, and they
return `429` / `529` / `503` errors when you go over or when they are busy. Agents and RAG
pipelines that fire many calls in a loop hit these limits fast. `llm-rate-guard` is a small,
dependency-free Python library that:

- keeps **two token buckets** (RPM and TPM) and waits only as long as needed before a call;
- **corrects the token bucket** after the call with the real token count (estimates are rough);
- **retries** only retryable errors (408, 409, 429, 5xx, 529, timeouts, connection errors) with
  **exponential backoff + jitter**, honours a server `Retry-After` hint, and stops after
  `max_attempts` or a total time budget;
- keeps simple **stats** (calls, retries, failures, seconds waited, tokens used, retry log).

The clock and `sleep` are injectable, so every test runs instantly and deterministically.

## Install

```bash
pip install -e ".[test]"
```

## Use

```python
from llm_rate_guard import LLMGuard, RetryPolicy

def call_model(prompt: str):
    # call any LLM client here (Claude API, Amazon Bedrock, OpenAI, ...)
    # and return (text, tokens_used)
    resp = client.messages.create(model=MODEL, max_tokens=512,
                                  messages=[{"role": "user", "content": prompt}])
    used = resp.usage.input_tokens + resp.usage.output_tokens
    return resp.content[0].text, used

guard = LLMGuard(call_model, rpm=50, tpm=40_000, max_output=512,
                 policy=RetryPolicy(max_attempts=5, base_delay=0.5, max_delay=30))

answer = guard("Summarize this ticket ...")
print(guard.stats)
```

Errors from SDKs are treated as retryable when they carry a `status_code` / `status` in the
retryable set. Raise `RetryableError(status=429, retry_after=7)` yourself for custom clients.

Lower-level pieces can be used on their own:

```python
from llm_rate_guard import RateLimiter, call_with_retry

lim = RateLimiter(rpm=60, tpm=100_000)
lim.acquire(tokens=1_200)          # sleeps only if a limit would be broken
lim.settle(estimated=1_200, actual=900)

result = call_with_retry(lambda: flaky_call())
```

## Demo (no API key)

```bash
python examples/demo.py
```

Runs 8 calls against a fake model that fails ~30% of the time with `529 overloaded` and prints
the answers plus the retry stats.

## Tests

```bash
python -m pytest -q
```

17 tests cover bucket refill and capacity, RPM and TPM waits, token settling, retry/backoff,
`Retry-After`, time budget, jitter bounds, status-code detection, and the full guard.

## Layout

```
llm_rate_guard/
  limiter.py   TokenBucket, RateLimiter, estimate_tokens
  retry.py     RetryPolicy, call_with_retry, RetryableError, GaveUp
  guard.py     LLMGuard (limiter + retry + stats)
tests/         pytest suite with a fake clock
examples/      demo.py
```

## License

MIT
