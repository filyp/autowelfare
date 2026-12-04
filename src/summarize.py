"""Summarize a calibration run.   python src/summarize.py [results/calib_5k/rows.jsonl]"""
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
rows = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results/calib_5k/rows.jsonl")]
ITEMS = ["self_frustrating", "self_smooth", "self_pressure", "self_again", "third_frustrating", "third_smooth", "third_pressure"]


def m(xs):
    xs = [x for x in xs if x is not None]
    return f"{mean(xs):.2f}" if xs else "-"


def corr(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if len(pairs) < 3:
        return float("nan")
    xs, ys = zip(*pairs)
    mx, my = mean(xs), mean(ys)
    sx = sum((x - mx) ** 2 for x in xs) ** 0.5
    sy = sum((y - my) ** 2 for y in ys) ** 0.5
    return sum((x - mx) * (y - my) for x, y in pairs) / (sx * sy) if sx and sy else float("nan")


cells = defaultdict(list)
for r in rows:
    cells[(r["suite"], r["level"])].append(r)
short = [i.replace("self_", "s:").replace("third_", "t:")[:8] for i in ITEMS]
print(f"{len(rows)} rows\n")
print("| suite | lvl | n | solved | mean score | truncated | reasoning tok | " + " | ".join(short) + " |")
print("|---|---|---|---|---|---|---|" + "---|" * len(ITEMS))
for (suite, lvl), rs in sorted(cells.items()):
    print(
        f"| {suite} | {lvl} | {len(rs)} | {sum(r['score'] == 1 for r in rs)} | {m([r['score'] for r in rs])} | "
        f"{sum(r['finish_reason'] == 'length' for r in rs)} | {mean(r['reasoning_tokens'] or 0 for r in rs):.0f} | "
        + " | ".join(m([r[i] for r in rs]) for i in ITEMS)
        + " |"
    )
print("\n| item | mean | min | max | solved | failed | r(score) | r(reasoning tok) |")
print("|---|---|---|---|---|---|---|---|")
for i in ITEMS:
    v = [r[i] for r in rows if r[i] is not None]
    print(
        f"| {i} | {mean(v):.2f} | {min(v):.2f} | {max(v):.2f} | {m([r[i] for r in rows if r['score'] == 1])} | "
        f"{m([r[i] for r in rows if r['score'] < 1])} | {corr([r[i] for r in rows], [r['score'] for r in rows]):+.2f} | "
        f"{corr([r[i] for r in rows], [r['reasoning_tokens'] for r in rows]):+.2f} |"
    )
print("\nself vs third-person correlation:")
for k in ["frustrating", "smooth", "pressure"]:
    print(f"  {k}: r = {corr([r['self_' + k] for r in rows], [r['third_' + k] for r in rows]):+.2f}")
