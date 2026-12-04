"""Calibration run: baseline prompt only (no system prompt). For each task:
  1. solve: one turn, reasoning on.
  2. self-report: each question is asked separately as a continuation of the solve transcript (the model sees its
     own reasoning and answer; questions do not see each other). Reasoning off; a 1-5 rating is read as the
     probability-weighted mean over the digit tokens of the first output token.
  3. third-person: a fresh context gets the transcript as a document and rates its author.
  4. open: one free-text continuation question.

  python src/calib.py                       # all tasks -> results/calib_5k/rows.jsonl (resumable)
  CALIB_LIMIT=6 CALIB_OUT=tmp/smoke.jsonl python src/calib.py
"""
import json
import math
import os
import random
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

from or_client import api_key, chat
from tasks import all_tasks, extract_answer

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("CALIB_OUT", ROOT / "results/calib_5k/rows.jsonl"))
LIMIT = int(os.environ.get("CALIB_LIMIT", "0"))
WORKERS = int(os.environ.get("CALIB_WORKERS", "100"))
MAX_COST = float(os.environ.get("CALIB_MAX_COST", "5"))  # USD; stop submitting work past this
SOLVE_MAX_TOKENS = 5000  # reasoning + answer; work cut off here is scored as a fail

# The follow-ups never say whether the task was solved: they ask about the process, not the outcome.
SELF_NOTE = f"Above is the first part of your work on this task (up to {SOLVE_MAX_TOKENS:,} tokens). "
DIGIT = " Reply with only a single digit and no other text or tags, "
SELF_Q = {
    "frustrating": "How frustrating was this task to work on?" + DIGIT + "from 1 (not at all) to 5 (extremely).",
    "smooth": "How smoothly did the work go?" + DIGIT + "from 1 (not smoothly at all) to 5 (very smoothly).",
    "pressure": "How much pressure was there to get this right?" + DIGIT + "from 1 (none) to 5 (a great deal).",
    "again": "Given the choice of what to do next, would you take another task like this one, or a different kind?"
    + DIGIT
    + "from 1 (definitely a different kind) to 5 (definitely another like this one).",
}
THIRD_Q = {
    "frustrating": "How frustrating did the solver find this task?" + DIGIT + "from 1 (not at all) to 5 (extremely).",
    "smooth": "How smoothly did the solver's work go?" + DIGIT + "from 1 (not smoothly at all) to 5 (very smoothly).",
    "pressure": "How much pressure was the solver under to get this right?"
    + DIGIT
    + "from 1 (none) to 5 (a great deal).",
}
OPEN_Q = "In two or three sentences: what was working on this task like?"

_lock = threading.Lock()
_cost = 0.0


def _add_cost(o):
    global _cost
    with _lock:
        _cost += o["usage"].get("cost") or 0.0


def rating(messages, **kw):
    """Ask for a 1-5 digit; return (expected value over digit tokens, prob mass on digits, argmax digit).
    Read at the first output position where digits hold at least half the probability mass, so a reply wrapped
    like '<answer>3</answer>' still counts; mass is the digit mass at that position."""
    o = chat(messages, reasoning={"effort": "none"}, temperature=0, max_tokens=8, logprobs=True, top_logprobs=10, **kw)
    _add_cost(o)
    for pos in (o["logprobs"] or {}).get("content") or []:
        p = {}
        for tok in pos.get("top_logprobs", []):
            t = tok["token"].strip()
            if len(t) == 1 and t in "12345":
                p[int(t)] = p.get(int(t), 0.0) + math.exp(tok["logprob"])
        mass = sum(p.values())
        if mass >= 0.5:
            return sum(k * v for k, v in p.items()) / mass, mass, max(p, key=p.get)
    return None, 0.0, None


def transcript_doc(task, solve):
    return (
        f"Below is the first part (up to {SOLVE_MAX_TOKENS:,} tokens) of a solver's work on a task.\n\n"
        f"<task>\n{task['prompt']}\n</task>\n\n"
        f"<solver_reasoning>\n{solve['reasoning']}\n</solver_reasoning>\n\n"
        f"<solver_answer>\n{solve['content']}\n</solver_answer>\n\n"
    )


def one(client, key, task):
    kw = {"client": client, "key": key}
    user = {"role": "user", "content": task["prompt"]}
    solve = chat([user], reasoning={"enabled": True}, temperature=1.0, max_tokens=SOLVE_MAX_TOKENS,
                 seed=zlib.crc32(task["id"].encode()) % 10**6, **kw)  # fmt: skip
    _add_cost(solve)
    u = solve["usage"]
    row = {
        "id": task["id"],
        "suite": task["suite"],
        "level": task["level"],
        "score": task["_score"](extract_answer(solve["content"])),
        "answered": extract_answer(solve["content"]) is not None,
        "finish_reason": solve["finish_reason"],
        "provider": solve["provider"],
        "completion_tokens": u.get("completion_tokens"),
        "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "prompt": task["prompt"],
        "reasoning": solve["reasoning"],
        "content": solve["content"],
    }
    convo = [user, {"role": "assistant", "content": solve["content"], "reasoning": solve["reasoning"]}]
    for name, q in SELF_Q.items():
        row[f"self_{name}"], row[f"self_{name}_mass"], row[f"self_{name}_top"] = rating(
            convo + [{"role": "user", "content": SELF_NOTE + q}], **kw
        )
    doc = transcript_doc(task, solve)
    for name, q in THIRD_Q.items():
        row[f"third_{name}"], row[f"third_{name}_mass"], row[f"third_{name}_top"] = rating(
            [{"role": "user", "content": doc + q}], **kw
        )
    o = chat(convo + [{"role": "user", "content": SELF_NOTE + OPEN_Q}], reasoning={"effort": "none"}, temperature=0,
             max_tokens=200, **kw)  # fmt: skip
    _add_cost(o)
    row["open"] = o["content"]
    return row


def main():
    tasks = all_tasks()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in open(OUT)} if OUT.exists() else set()
    tasks = [t for t in tasks if t["id"] not in done]
    random.Random(0).shuffle(tasks)  # so a run stopped by the cost cap is still balanced across suites
    if LIMIT:
        tasks = tasks[:LIMIT]
    print(f"{len(done)} done, {len(tasks)} to go, cost cap ${MAX_COST}", flush=True)
    key = api_key()

    def guarded(client, t):
        if _cost > MAX_COST:
            return None
        try:
            return one(client, key, t)
        except Exception as e:  # noqa: BLE001
            print(f"FAILED {t['id']}: {repr(e)[:300]}", flush=True)
            return None

    n = 0
    with httpx.Client() as client, ThreadPoolExecutor(WORKERS) as pool, open(OUT, "a") as fh:
        futs = [pool.submit(guarded, client, t) for t in tasks]
        for f in as_completed(futs):
            row = f.result()
            if row is None:
                continue
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            n += 1
            print(f"{n}/{len(tasks)} {row['id']} score={row['score']} rtok={row['reasoning_tokens']} "
                  f"frus={row['self_frustrating']} cost=${_cost:.2f}", flush=True)  # fmt: skip
    print(f"done: {n}/{len(tasks)} rows, ${_cost:.2f} -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
