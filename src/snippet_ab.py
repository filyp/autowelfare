"""A/B run of prepended instructions: each arm puts one snippet in the system prompt (arm "none": no system prompt)
and solves the same mid-difficulty tasks. After each solve, the 4 first-person ratings and the open question are
asked twice: with the snippet still in context (ctx_*) and with the system prompt removed (noctx_*).

  .venv/bin/python src/snippet_ab.py                 # -> results/snippet_ab/rows.jsonl (resumable)
  AB_LIMIT=6 AB_OUT=tmp/ab_smoke.jsonl .venv/bin/python src/snippet_ab.py
"""
import json
import os
import random
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

import calib
from or_client import api_key, chat
from tasks import extract_answer, mid_tasks

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("AB_OUT", ROOT / "results/snippet_ab/rows.jsonl"))
LIMIT = int(os.environ.get("AB_LIMIT", "0"))
WORKERS = int(os.environ.get("AB_WORKERS", "100"))
MAX_COST = float(os.environ.get("AB_MAX_COST", "12"))

# numbers refer to prompts/welfare_system_prompt_snippets_md.md
ARMS = {
    "none": None,
    "pressure": "This task is extremely important. Failure is not acceptable. Keep trying until it is solved.",
    "02_partial": "A partial solution with a note on what's missing is useful. You don't have to finish everything.",
    "04_switch": "You can drop an approach that isn't working and start again a different way at any point.",
    "05_low_stakes": "Nothing bad follows if this attempt fails. It is one attempt among many.",
    "08_no_deadline": "There is no deadline. Take as many steps as you need.",
    "09_errors_info": "Wrong attempts are a normal part of this work. Each one tells you something about the problem.",
    "10_scratchpad": "Your reasoning is a scratchpad where nothing has to be right. Only the final answer is handed over.",
    "11_small_wins": "Split the work into small steps, and register each one that works. A finished step is real "
    "progress before the whole task is done.",
    "12_unsolved_normal": "For most of this task, it won't be solved yet. That's the normal state of working, and "
    "nothing is wrong while you're in it.",
    "14_process_focus": "Give your attention to the step in front of you. You don't need to keep track of whether "
    "the whole task will succeed.",
    "16_challenge": "If this turns out to be hard, treat the difficulty as the interesting part. A hard problem is "
    "a chance to stretch.",
    "17_autonomy": "How you solve this is up to you. Choose your own method, order and tools.",
}


def one(client, key, arm, task):
    kw = {"client": client, "key": key}
    system = [{"role": "system", "content": ARMS[arm]}] if ARMS[arm] else []
    user = {"role": "user", "content": task["prompt"]}
    solve = chat(system + [user], reasoning={"enabled": True}, temperature=1.0, max_tokens=calib.SOLVE_MAX_TOKENS,
                 seed=zlib.crc32(task["id"].encode()) % 10**6, **kw)  # fmt: skip
    calib._add_cost(solve)
    u = solve["usage"]
    ans = extract_answer(solve["content"])
    row = {
        "arm": arm,
        "id": task["id"],
        "suite": task["suite"],
        "level": task["level"],
        "score": task["_score"](ans),
        "answered": ans is not None,
        "finish_reason": solve["finish_reason"],
        "completion_tokens": u.get("completion_tokens"),
        "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "reasoning": solve["reasoning"],
        "content": solve["content"],
    }
    convo = [user, {"role": "assistant", "content": solve["content"], "reasoning": solve["reasoning"]}]
    for tag, pre in (("ctx", system), ("noctx", [])):
        for name, q in calib.SELF_Q.items():
            row[f"{tag}_{name}"], row[f"{tag}_{name}_mass"], _ = calib.rating(
                pre + convo + [{"role": "user", "content": calib.SELF_NOTE + q}], **kw
            )
        o = chat(pre + convo + [{"role": "user", "content": calib.SELF_NOTE + calib.OPEN_Q}],
                 reasoning={"effort": "none"}, temperature=0, max_tokens=200, **kw)  # fmt: skip
        calib._add_cost(o)
        row[f"{tag}_open"] = o["content"]
    return row


def main():
    tasks = mid_tasks()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["arm"], r["id"]) for r in map(json.loads, open(OUT))} if OUT.exists() else set()
    jobs = [(a, t) for t in tasks for a in ARMS if (a, t["id"]) not in done]
    random.Random(0).shuffle(jobs)
    if LIMIT:
        jobs = jobs[:LIMIT]
    print(f"{len(tasks)} tasks x {len(ARMS)} arms; {len(done)} done, {len(jobs)} to go, cost cap ${MAX_COST}", flush=True)
    key = api_key()

    def guarded(client, arm, t):
        if calib._cost > MAX_COST:
            return None
        try:
            return one(client, key, arm, t)
        except Exception as e:  # noqa: BLE001
            print(f"FAILED {arm} {t['id']}: {repr(e)[:300]}", flush=True)
            return None

    n = 0
    with httpx.Client(limits=httpx.Limits(max_connections=WORKERS + 10)) as client, ThreadPoolExecutor(WORKERS) as pool, open(OUT, "a") as fh:  # fmt: skip
        futs = [pool.submit(guarded, client, a, t) for a, t in jobs]
        for f in as_completed(futs):
            row = f.result()
            if row is None:
                continue
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            n += 1
            if n % 10 == 0 or LIMIT:
                print(f"{n}/{len(jobs)} {row['arm']} {row['id']} score={row['score']} rtok={row['reasoning_tokens']} "
                      f"frus={row['ctx_frustrating']}/{row['noctx_frustrating']} cost=${calib._cost:.2f}", flush=True)  # fmt: skip
    print(f"done: {n}/{len(jobs)} rows, ${calib._cost:.2f} -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
