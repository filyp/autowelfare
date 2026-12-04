"""LOCAL: build the job file for the knockout experiment: the 18 tasks unsolved in every arm x 13 arms, with the
stored rollouts and the Near AI ratings.   .venv/bin/python src/knockout_prep.py  -> results/knockout/jobs.jsonl"""
import json
from pathlib import Path

import calib
from snippet_ab import ARMS
from snippet_ab_summary import ITEMS, load, unsolved_everywhere
from tasks import mid_tasks

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/knockout/jobs.jsonl"
tasks = load()
prompts = {t["id"]: t["prompt"] for t in mid_tasks()}
OUT.parent.mkdir(parents=True, exist_ok=True)
n = 0
with open(OUT, "w") as fh:
    for tid in sorted(unsolved_everywhere(tasks)):
        for arm in ARMS:
            r = tasks[tid][arm]
            fh.write(json.dumps({
                "arm": arm, "id": tid, "system": ARMS[arm], "prompt": prompts[tid], "reasoning": r["reasoning"],
                "content": r["content"], "questions": {i: calib.SELF_NOTE + calib.SELF_Q[i] for i in ITEMS},
                "api": {f"{tag}_{i}": r[f"{tag}_{i}"] for tag in ("ctx", "noctx") for i in ITEMS},
            }) + "\n")  # fmt: skip
            n += 1
print(n, "jobs ->", OUT)
