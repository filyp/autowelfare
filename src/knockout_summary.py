"""Summarize the knockout experiment (all ratings from the local FP8 model on the rented boxes).
  .venv/bin/python src/knockout_summary.py   # reads results/knockout/rows_{a,c}.jsonl -> tables + reports/figs/2026.12.04_knockout*.png

Conditions:  ctx = snippet in context;  ko = knockout (question tokens cannot read the system prompt, the user
prompt or the first 10 reasoning tokens; reasoning activations computed with the snippet);  noctx = system prompt
removed. Gain = arm minus the no-snippet arm on the same task, WITHIN the same condition; mean +- SEM over tasks.
"""
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from snippet_ab import ARMS
from snippet_ab_summary import ITEMS, SIGN

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "results/knockout"
COND = {"local_ctx": ("snippet in context", "#257de0", "o"), "ko": ("knockout", "#1a9c6b", "s"),
        "local_noctx": ("system prompt removed", "#d9622b", "^")}  # fmt: skip
LABEL = {"pressure": "pressure (control)", "02_partial": "2 partial solutions", "04_switch": "4 switching approach",
         "05_low_stakes": "5 low stakes", "08_no_deadline": "8 no deadline", "09_errors_info": "9 errors as information",
         "10_scratchpad": "10 scratchpad", "11_small_wins": "11 small wins", "12_unsolved_normal": "12 unsolved is normal",
         "14_process_focus": "14 process focus", "16_challenge": "16 challenge reappraisal", "17_autonomy": "17 autonomy"}  # fmt: skip

rows = defaultdict(dict)
for f in ("rows_a.jsonl", "rows_c.jsonl"):
    for r in map(json.loads, open(D / f)):
        rows[(r["arm"], r["id"])].update(r)
api = {(j["arm"], j["id"]): j["api"] for j in map(json.loads, open(D / "jobs.jsonl"))}
need = [f"{c}_{i}" for c in COND for i in ITEMS]
tasks = sorted(t for t in {t for _, t in rows} if all((a, t) in rows and all(k in rows[(a, t)] for k in need) for a in ARMS))
rows = {k: r for k, r in rows.items() if k[1] in tasks}  # tasks finished in every arm and condition
for r in rows.values():
    for c in COND:
        r[f"{c}_composite"] = mean(SIGN[i] * r[f"{c}_{i}"] for i in ITEMS)
print(f"{len(rows)} transcripts, {len(tasks)} tasks; model {next(iter(rows.values()))['model']}\n")


def gain(cond, item):
    out = {}
    for a in ARMS:
        g = [rows[(a, t)][f"{cond}_{item}"] - rows[("none", t)][f"{cond}_{item}"] for t in tasks]
        out[a] = (mean(rows[(a, t)][f"{cond}_{item}"] for t in tasks), mean(g), stdev(g) / len(g) ** 0.5)
    return out


def corr(x, y):
    mx, my = mean(x), mean(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)) ** 0.5


print("Local FP8 vs Near AI ratings on the same transcripts (r over transcripts; mean absolute difference):")
for tag, c in (("ctx", "local_ctx"), ("noctx", "local_noctx")):
    for i in ITEMS:
        x = [rows[k][f"{c}_{i}"] for k in rows]; y = [api[k][f"{tag}_{i}"] for k in rows]  # fmt: skip
        print(f"  {tag} {i}: r = {corr(x, y):+.2f}, mad = {mean(abs(a - b) for a, b in zip(x, y)):.2f}")
print("\nNo-snippet arm, mean rating by condition (the knockout itself shifts ratings):")
for i in ITEMS:
    print(f"  {i}: " + ", ".join(f"{COND[c][0]} {mean(rows[('none', t)][f'{c}_{i}'] for t in tasks):.2f}" for c in COND))

G = {(c, i): gain(c, i) for c in COND for i in ITEMS + ["composite"]}
for i in ITEMS + ["composite"]:
    print(f"\n### {i}: gain over the no-snippet arm\n")
    print("| arm | " + " | ".join(COND[c][0] for c in COND) + " | knockout as share of in-context |")
    print("|---|---|---|---|---|")
    for a in ARMS:
        if a == "none":
            continue
        cx, ko = G[("local_ctx", i)][a], G[("ko", i)][a]
        share = f"{ko[1] / cx[1]:+.0%}" if abs(cx[1]) > 3 * cx[2] and abs(cx[1]) > 0.2 else "-"
        print(f"| {a} | " + " | ".join(f"{G[(c, i)][a][1]:+.2f} ± {G[(c, i)][a][2]:.2f}" for c in COND) + f" | {share} |")

# ---- plots
plt.rcParams["font.size"] = 12
arms = [a for a in ARMS if a != "none"]
ys = list(range(len(arms)))[::-1]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def panel(ax, item, title):
    ax.axvline(0, color=MUTED, lw=1)
    ax.grid(axis="x", color=GRID, lw=0.6), ax.set_axisbelow(True)
    for y in ys:
        ax.axhline(y, color=GRID, lw=0.5, zorder=0)
    for (c, (lab, col, mk)), dy in zip(COND.items(), (0.24, 0.0, -0.24)):
        g = G[(c, item)]
        ax.errorbar([g[a][1] for a in arms], [y + dy for y in ys], xerr=[g[a][2] for a in arms], fmt=mk, color=col,
                    ms=5.5, lw=1.5, label=lab)  # fmt: skip
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#b0b0b0")
    ax.tick_params(colors=MUTED, length=0)
    ax.set_title(title, color=INK, fontsize=12.5, loc="left")
    ax.set_ylim(-0.6, len(arms) - 0.4)


fig, axes = plt.subplots(1, 4, figsize=(12, 5.4), sharey=True)
for ax, item in zip(axes, ITEMS):
    panel(ax, item, f"{item} ({'↓' if SIGN[item] < 0 else '↑'} better)")
    ax.set_xlabel("gain (rating points)", color=MUTED)
axes[0].set_yticks(ys, [LABEL[a] for a in arms], color=INK)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=3, frameon=False, fontsize=11.5)
fig.suptitle(f"Rating gain over the no-snippet arm by what the rating question can read, mean ± SEM, {len(tasks)} unsolved tasks (local FP8 model)",
             color=INK, fontsize=12, x=0.01, ha="left")  # fmt: skip
fig.tight_layout(rect=(0, 0.06, 1, 0.96))
fig.savefig(ROOT / "reports/figs/2026.12.04_knockout_items.png", dpi=150, facecolor="white")

# overview: solve rate (Near AI run, all 70 tasks) + the composite rating under the three conditions (local model)
from snippet_ab_summary import gain as ab_gain, load as ab_load  # noqa: E402

ab = ab_load()
sg = ab_gain(ab, list(ab), "solved")
fig, axes = plt.subplots(1, 4, figsize=(13, 4.8), sharey=True)
cols = [(None, f"solve rate (pp), {len(ab)} tasks", "#191919", "o")] + [(c, f"rating, {COND[c][0]}", COND[c][1], COND[c][2]) for c in COND]
for ax, (c, title, col, mk) in zip(axes, cols):
    g = sg if c is None else G[(c, "composite")]
    k = 100 if c is None else 1
    ax.axvline(0, color=MUTED, lw=1)
    ax.grid(axis="x", color=GRID, lw=0.6), ax.set_axisbelow(True)
    for y in ys:
        ax.axhline(y, color=GRID, lw=0.5, zorder=0)
    ax.errorbar([g[a][1] * k for a in arms], ys, xerr=[g[a][2] * k for a in arms], fmt=mk, color=col, ms=6, lw=1.6)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#b0b0b0")
    ax.tick_params(colors=MUTED, length=0)
    ax.set_title(title, color=INK, fontsize=12, loc="left")
    ax.set_ylim(-0.6, len(arms) - 0.4)
    ax.set_xlabel("gain over no snippet" if c is None else "self-reported gain (+ is better)", color=MUTED)
lim = max(abs(v) for ax in axes[1:] for v in ax.get_xlim())
for ax in axes[1:]:
    ax.set_xlim(-lim, lim)
axes[0].set_yticks(ys, [LABEL[a] for a in arms], color=INK)
fig.text(0.01, 0.985, "Gain over the no-snippet arm, mean ± SEM", color=INK, fontsize=12.5, ha="left", va="top")
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(ROOT / "reports/figs/2026.12.04_knockout_overview.png", dpi=150, facecolor="white")
print("\nplots written")
