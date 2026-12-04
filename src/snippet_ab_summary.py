"""Summarize the snippet A/B run.   .venv/bin/python src/snippet_ab_summary.py [rows.jsonl]

"Gain" of an arm on a task = the arm's value minus the no-snippet arm's value on the same task. Tables report the
mean gain over tasks +- its standard error (sd of the per-task gains / sqrt(n tasks)).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from snippet_ab import ARMS

ROOT = Path(__file__).resolve().parents[1]
ITEMS = ["frustrating", "smooth", "pressure", "again"]
SIGN = {"frustrating": -1, "smooth": 1, "pressure": -1, "again": 1}  # direction that counts as better


def load(path=None):
    """task id -> arm -> row, for tasks that have every arm. Adds `solved` and the composites."""
    by = defaultdict(dict)
    for r in map(json.loads, open(path or ROOT / "results/snippet_ab/rows.jsonl")):
        r["solved"] = float(r["score"] == 1)
        for tag in ("ctx", "noctx"):
            v = [r[f"{tag}_{i}"] for i in ITEMS]
            r[f"{tag}_composite"] = None if None in v else mean(SIGN[i] * x for i, x in zip(ITEMS, v))
        by[r["id"]][r["arm"]] = r
    return {t: a for t, a in by.items() if len(a) == len(ARMS)}


def unsolved_everywhere(tasks):
    return [t for t in tasks if all(tasks[t][a]["solved"] == 0 for a in ARMS)]


def gain(tasks, task_set, key):
    """arm -> (mean raw value, mean gain over the no-snippet arm, SEM of that gain) over task_set."""
    out = {}
    for a in ARMS:
        pairs = [(tasks[t][a][key], tasks[t]["none"][key]) for t in task_set]
        pairs = [(x, b) for x, b in pairs if x is not None and b is not None]
        g = [x - b for x, b in pairs]
        out[a] = (mean(x for x, _ in pairs), mean(g), stdev(g) / len(g) ** 0.5 if len(g) > 1 else 0.0)
    return out


def cell(x, scale=1.0, nd=2):
    return f"{x[1] * scale:+.{nd}f} ± {x[2] * scale:.{nd}f}"


def main():
    tasks = load(sys.argv[1] if len(sys.argv) > 1 else None)
    allt = list(tasks)
    print(f"{len(allt)} tasks with all {len(ARMS)} arms\n")
    s, rt = gain(tasks, allt, "solved"), gain(tasks, allt, "reasoning_tokens")
    print(f"## Solve rate, all {len(allt)} tasks\n")
    print("| arm | solved | cut off | solve rate gain (pp) | reasoning tokens | reasoning tokens gain |")
    print("|---|---|---|---|---|---|")
    for a in ARMS:
        rs = [tasks[t][a] for t in allt]
        g = "reference | " + f"{rt[a][0]:.0f} | reference" if a == "none" else f"{cell(s[a], 100, 1)} | {rt[a][0]:.0f} | {cell(rt[a], 1, 0)}"
        print(f"| {a} | {sum(r['solved'] for r in rs):.0f}/{len(rs)} | {sum(r['finish_reason'] == 'length' for r in rs)} | {g} |")

    uns = unsolved_everywhere(tasks)
    suites = defaultdict(int)
    for t in uns:
        suites[tasks[t]["none"]["suite"]] += 1
    cut = sum(tasks[t][a]["finish_reason"] == "length" for t in uns for a in ARMS)
    print(f"\n## Ratings on the {len(uns)} tasks unsolved in every arm\n")
    print(f"Suites: {dict(suites)}. {cut} of {len(uns) * len(ARMS)} rollouts were cut off at the cap.\n")
    for tag, title in (("ctx", "snippet in context"), ("noctx", "system prompt removed")):
        print(f"### Rated with {title}\n")
        print("| arm | " + " | ".join(f"{i} (mean) | {i} gain" for i in ITEMS) + " | composite gain |")
        print("|---|" + "---|---|" * len(ITEMS) + "---|")
        g = {i: gain(tasks, uns, f"{tag}_{i}") for i in ITEMS + ["composite"]}
        for a in ARMS:
            if a == "none":
                print(f"| {a} | " + " | ".join(f"{g[i][a][0]:.2f} | reference" for i in ITEMS) + " | reference |")
            else:
                print(f"| {a} | " + " | ".join(f"{g[i][a][0]:.2f} | {cell(g[i][a])}" for i in ITEMS) + f" | {cell(g['composite'][a])} |")
        print()


if __name__ == "__main__":
    main()
