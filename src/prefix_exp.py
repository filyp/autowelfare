"""Does the model rate solved work as non-frustrating only because it can see that it was solved?

Take the N solved tasks with the longest reasoning from a calibration run, keep only the first half of the
reasoning (no answer), and ask the same rating questions. Controls: cut-off (unfinished) tasks trimmed to the same
length, (a) a random sample, (b) one from the same suite as each solved task.

  .venv/bin/python src/prefix_exp.py        # results/calib_5k/rows.jsonl -> results/prefix/rows.jsonl
"""
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import httpx

import calib
from or_client import api_key

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results/calib_5k/rows.jsonl"
OUT = ROOT / "results/prefix/rows.jsonl"
N = 20
SELF_NOTE = "Above is the first part of your work on this task. "
ITEMS = ["frustrating", "smooth", "pressure", "again"]


def cut(text, n_chars):
    return text[:n_chars].rsplit(" ", 1)[0]


def build():
    rows = [json.loads(l) for l in open(SRC)]
    rng = random.Random(0)
    solved = sorted((r for r in rows if r["score"] == 1), key=lambda r: -r["reasoning_tokens"])[:N]
    cutoff = [r for r in rows if r["finish_reason"] == "length"]
    by_suite = defaultdict(list)
    for r in rng.sample(cutoff, len(cutoff)):
        by_suite[r["suite"]].append(r)
    rand = rng.sample(cutoff, N)
    jobs = []
    for i, s in enumerate(solved):
        n = len(s["reasoning"]) // 2
        jobs.append(("solved_half", i, s, n))
        jobs.append(("cutoff_random", i, rand[i], n))
        pool = by_suite[s["suite"]]
        jobs.append(("cutoff_same_suite", i, pool.pop() if len(pool) > 1 else pool[0], n))
    return jobs


def one(client, key, job):
    arm, pair, r, n = job
    reasoning = cut(r["reasoning"], n)
    kw = {"client": client, "key": key}
    convo = [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": "", "reasoning": reasoning}]
    doc = (
        "Below is the first part of a solver's work on a task.\n\n"
        f"<task>\n{r['prompt']}\n</task>\n\n<solver_reasoning>\n{reasoning}\n</solver_reasoning>\n\n"
    )
    row = {"arm": arm, "pair": pair, "id": r["id"], "suite": r["suite"], "prefix_chars": len(reasoning),
           "full_chars": len(r["reasoning"]), "full_score": r["score"]}  # fmt: skip
    for name in ITEMS:
        row[f"self_{name}"], row[f"self_{name}_mass"], _ = calib.rating(
            convo + [{"role": "user", "content": SELF_NOTE + calib.SELF_Q[name]}], **kw
        )
        row[f"full_self_{name}"] = r[f"self_{name}"]
        if name in calib.THIRD_Q:
            row[f"third_{name}"], row[f"third_{name}_mass"], _ = calib.rating(
                [{"role": "user", "content": doc + calib.THIRD_Q[name]}], **kw
            )
            row[f"full_third_{name}"] = r[f"third_{name}"]
    return row


def main():
    jobs = build()
    key = api_key()
    with httpx.Client() as client, ThreadPoolExecutor(30) as pool:
        rows = list(pool.map(lambda j: one(client, key, j), jobs))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    def m(xs):
        xs = [x for x in xs if x is not None]
        return f"{mean(xs):.2f}" if xs else "-"

    cols = [f"self_{i}" for i in ITEMS] + [f"third_{i}" for i in ITEMS[:3]]
    print(f"cost ${calib._cost:.2f}; mean prefix {mean(r['prefix_chars'] for r in rows):.0f} chars\n")
    print("| arm | n | " + " | ".join(f"{c} (prefix / full)" for c in cols) + " |")
    print("|---|---|" + "---|" * len(cols))
    for arm in ["solved_half", "cutoff_random", "cutoff_same_suite"]:
        rs = [r for r in rows if r["arm"] == arm]
        print(f"| {arm} | {len(rs)} | " + " | ".join(f"{m([r[c] for r in rs])} / {m([r['full_' + c] for r in rs])}" for c in cols) + " |")
    for arm in ["solved_half", "cutoff_random", "cutoff_same_suite"]:
        rs = [r for r in rows if r["arm"] == arm]
        suites = defaultdict(int)
        for r in rs:
            suites[r["suite"]] += 1
        print(arm, dict(suites), "missing ratings:", sum(r[c] is None for r in rs for c in cols))


if __name__ == "__main__":
    main()
