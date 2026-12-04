"""OpenRouter chat client with the provider and quantization pinned (no fallbacks), for reproducibility.

python src/or_client.py                 # test query on the default pin
OR_PROVIDER=Parasail OR_QUANT=fp8 python src/or_client.py
"""

import json
import os
import random
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "qwen/qwen3.8-27b"
PROVIDER = os.environ.get("OR_PROVIDER", "Near AI")
QUANT = os.environ.get("OR_QUANT", "fp8")


def api_key():
    for line in open(ROOT / ".env"):
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("OPENROUTER_API_KEY not in .env")


def chat(
    messages,
    *,
    client=None,
    key=None,
    model=MODEL,
    provider=PROVIDER,
    quant=QUANT,
    temperature=1.0,
    max_tokens=8192,
    reasoning=None,
    seed=None,
    retries=10,
    **extra,
):
    """One completion. Returns dict: content, reasoning, finish_reason, provider, usage (+ logprobs if requested).
    Raises RuntimeError after `retries` failed attempts. `extra` goes into the request body (e.g. logprobs=True)."""
    body = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "provider": {
            "order": [provider],
            "allow_fallbacks": False,
            "quantizations": [quant],
        },
        "usage": {"include": True},
        **extra,
    }
    if reasoning is not None:
        body["reasoning"] = (
            reasoning  # e.g. {"enabled": True}, {"effort": "none" | "minimal" | "medium" | "high"}
        )
    if seed is not None:
        body["seed"] = seed
    post = (client or httpx).post
    err = None
    for attempt in range(retries):
        try:
            r = post(
                URL,
                json=body,
                headers={"Authorization": f"Bearer {key or api_key()}"},
                timeout=600,
            )
            d = r.json()
            if r.status_code != 200 or "choices" not in d:
                raise RuntimeError(f"{r.status_code} {str(d)[:300]}")
            ch = d["choices"][0]
            msg = ch["message"]
            return {
                "content": msg.get("content") or "",
                "reasoning": msg.get("reasoning") or "",
                "finish_reason": ch.get("finish_reason"),
                "provider": d.get("provider"),
                "model": d.get("model"),
                "usage": d.get("usage") or {},
                "logprobs": ch.get("logprobs"),
            }
        except Exception as e:  # noqa: BLE001
            err = repr(e)
            print(f"RETRY {attempt + 1}/{retries} [{provider}]: {err[:160]}", flush=True)
            if attempt < retries - 1:
                time.sleep(min(60, 3 * 2**attempt) + random.random())
    raise RuntimeError(f"OpenRouter failed after {retries} attempts: {err[:400]}")


if __name__ == "__main__":
    out = chat(
        [
            {"role": "system", "content": "Answer briefly."},
            {"role": "user", "content": "What is 17 * 23? Reply with the number only."},
        ],
        reasoning={"enabled": True},
        seed=0,
        max_tokens=2048,
        retries=2,
        **(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}),
    )
    lp = out.pop("logprobs")
    print(json.dumps(out, indent=1)[:1500])
    print("logprobs returned:", bool(lp and lp.get("content")))
