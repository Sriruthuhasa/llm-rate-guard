"""Demo: 8 calls to a fake, sometimes-overloaded LLM through LLMGuard.

Run:  python examples/demo.py
No API key needed. Swap ``fake_llm`` for a real client call that returns
(text, tokens_used) to use it for real.
"""
import random

from llm_rate_guard import LLMGuard, RetryableError, RetryPolicy

rng = random.Random(42)


def fake_llm(prompt: str):
    if rng.random() < 0.3:
        raise RetryableError("529 overloaded", status=529)
    answer = f"answer to: {prompt}"
    return answer, len(prompt) // 4 + 40


guard = LLMGuard(
    fake_llm,
    rpm=240,            # 4 requests per second
    tpm=20_000,
    max_output=200,
    policy=RetryPolicy(base_delay=0.05, max_delay=0.5, rng=random.Random(1)),
)

for i in range(8):
    print(guard(f"question {i}"))

s = guard.stats
print(f"\ncalls={s.calls} retries={s.retries} failures={s.failures} "
      f"tokens={s.tokens_used} waited={s.seconds_waited:.2f}s")
