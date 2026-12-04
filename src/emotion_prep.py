"""LOCAL: rollouts to read emotion vectors on -> results/emotions/read_jobs.jsonl
(910 from the snippet A/B run, 210 from the 5k calibration run)."""
import json
from pathlib import Path

from snippet_ab import ARMS
from tasks import all_tasks

ROOT = Path(__file__).resolve().parents[1]
prompts = {t["id"]: t["prompt"] for t in all_tasks()}
n = 0
with open(ROOT / "results/emotions/read_jobs.jsonl", "w") as fh:
    for r in map(json.loads, open(ROOT / "results/snippet_ab/rows.jsonl")):
        fh.write(json.dumps({"key": f"ab|{r['arm']}|{r['id']}", "system": ARMS[r["arm"]], "prompt": prompts[r["id"]],
                             "reasoning": r["reasoning"], "content": r["content"]}) + "\n")  # fmt: skip
        n += 1
    for r in map(json.loads, open(ROOT / "results/calib_5k/rows.jsonl")):
        fh.write(json.dumps({"key": f"calib|none|{r['id']}", "system": None, "prompt": r["prompt"],
                             "reasoning": r["reasoning"], "content": r["content"]}) + "\n")  # fmt: skip
        n += 1
print(n, "rollouts")
