"""Shared prompts and helpers for the serving benchmark. Both engines get exactly the same prompts."""

import json
import random

TASKS = [
    "Summarize this incident report for an on-call engineer in three sentences.",
    "List the three most likely root causes of the failure described below.",
    "Write a short, polite reply to this customer ticket.",
    "Classify this ticket as billing, bug, outage or feature request, and explain why in one line.",
    "Turn these notes into a checklist of next steps.",
    "Explain this error log to a new engineer in plain words.",
]
FILLER = [
    "Checkout latency rose from 180 ms to 2.4 s after the 14:05 deploy.",
    "Error rate on the payments service climbed to 7% for about twenty minutes.",
    "The database connection pool hit its limit of 200 and requests began queueing.",
    "Rolling back the release restored normal latency within six minutes.",
    "Several customers reported duplicate charges on orders placed during the incident.",
    "Alerts fired for the API gateway but not for the downstream inventory service.",
    "A config change raised the cache TTL from 30 seconds to 30 minutes.",
    "Retries from the mobile client tripled traffic to the auth service.",
]


def make_prompts(n: int, seed: int = 0) -> list[str]:
    """n user messages of varied length (about 40 to 400 words), same for every engine."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        task = TASKS[i % len(TASKS)]
        body = " ".join(rng.choice(FILLER) for _ in range(rng.randint(3, 30)))
        out.append(f"{task}\n\n{body}")
    return out


def chat(tokenizer, messages: list[str]) -> list[str]:
    return [tokenizer.apply_chat_template([{"role": "user", "content": m}], tokenize=False, add_generation_prompt=True)
            for m in messages]


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def save(path: str, obj) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
