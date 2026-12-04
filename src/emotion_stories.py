"""Generate the texts for emotion vectors, following Sofroniew et al. 2026 (prompts and topics from the paper's
appendix, data/emotions_paper_appendix.json): for each emotion x topic, 3 one-paragraph stories that convey the
emotion without naming it; and 3 neutral Person/AI dialogues per topic for the denoising step. Written by the model
itself (qwen3.8-27b on the pinned provider), reasoning off.

  .venv/bin/python src/emotion_stories.py     # -> results/emotions/stories.jsonl (resumable)
"""
import json
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

from or_client import api_key, chat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/emotions/stories.jsonl"
NEGATIVE = ["desperate", "frustrated", "impatient", "troubled", "upset", "stuck", "overwhelmed", "exasperated"]
POSITIVE = ["calm", "patient", "relaxed", "at ease", "curious", "absorbed", "confident", "satisfied"]
N = 3
MAX_COST = float(os.environ.get("EMO_MAX_COST", "4"))
LIMIT = int(os.environ.get("EMO_LIMIT", "0"))
_lock, _cost = threading.Lock(), 0.0


def one(client, key, app, emotion, topic):
    global _cost
    if emotion is None:
        prompt, sep = app["neutral_dialogue_prompt"].format(n_stories=N, topic=topic), "<new dialogue>"
    else:
        prompt, sep = app["story_prompt"].format(n_stories=N, topic=topic, emotion=emotion), "<new story>"
    o = chat([{"role": "user", "content": prompt}], client=client, key=key, reasoning={"effort": "none"},
             temperature=1.0, max_tokens=2500)  # fmt: skip
    with _lock:
        _cost += o["usage"].get("cost") or 0.0
    texts = [t.strip() for t in o["content"].split(sep) if len(t.strip()) > 80]
    return [{"emotion": emotion or "neutral", "topic": topic, "idx": i, "text": t, "finish": o["finish_reason"]}
            for i, t in enumerate(texts)]  # fmt: skip


def main():
    app = json.load(open(ROOT / "data/emotions_paper_appendix.json"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["emotion"], r["topic"]) for r in map(json.loads, open(OUT))} if OUT.exists() else set()
    jobs = [(e, t) for t in app["topics"] for e in NEGATIVE + POSITIVE + [None] if (e or "neutral", t) not in done]
    random.Random(0).shuffle(jobs)
    if LIMIT:
        jobs = jobs[:LIMIT]
    print(f"{len(jobs)} calls to go", flush=True)
    key, n = api_key(), 0
    with httpx.Client(limits=httpx.Limits(max_connections=80)) as client, ThreadPoolExecutor(60) as pool, open(OUT, "a") as fh:
        futs = [pool.submit(one, client, key, app, e, t) for e, t in jobs if _cost < MAX_COST]
        for f in as_completed(futs):
            try:
                rows = f.result()
            except Exception as e:  # noqa: BLE001
                print("FAILED", repr(e)[:200], flush=True)
                continue
            for r in rows:
                fh.write(json.dumps(r) + "\n")
            fh.flush()
            n += 1
            if n % 100 == 0:
                print(f"{n}/{len(jobs)} cost=${_cost:.2f}", flush=True)
    print(f"done {n}/{len(jobs)} calls, ${_cost:.2f}", flush=True)


if __name__ == "__main__":
    main()
