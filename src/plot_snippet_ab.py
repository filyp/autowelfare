"""Plots for the snippet A/B run: gain of each arm over the no-snippet arm, mean over tasks +- 1 SEM.
  .venv/bin/python src/plot_snippet_ab.py     # -> reports/figs/2026.12.04_ab_{overview,items}{,_all70}.png"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from snippet_ab import ARMS
from snippet_ab_summary import ITEMS, SIGN, gain, load, unsolved_everywhere

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "reports/figs"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
CTX, NOCTX, SOLVE = "#257de0", "#d9622b", "#191919"
plt.rcParams["font.size"] = 12
LABEL = {"pressure": "pressure (control)", "02_partial": "2 partial solutions", "04_switch": "4 switching approach",
         "05_low_stakes": "5 low stakes", "08_no_deadline": "8 no deadline", "09_errors_info": "9 errors as information",
         "10_scratchpad": "10 scratchpad", "11_small_wins": "11 small wins", "12_unsolved_normal": "12 unsolved is normal",
         "14_process_focus": "14 process focus", "16_challenge": "16 challenge reappraisal", "17_autonomy": "17 autonomy"}  # fmt: skip
arms = [a for a in ARMS if a != "none"]
ys = list(range(len(arms)))[::-1]
tasks = load()
uns = unsolved_everywhere(tasks)


def style(ax, title):
    ax.axvline(0, color=MUTED, lw=1)
    ax.grid(axis="x", color=GRID, lw=0.6), ax.set_axisbelow(True)
    for y in ys:
        ax.axhline(y, color=GRID, lw=0.5, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#b0b0b0")
    ax.tick_params(colors=MUTED, length=0)
    ax.set_title(title, color=INK, fontsize=12.5, loc="left")
    ax.set_ylim(-0.6, len(arms) - 0.4)


def dots(ax, g, color, marker="o", dy=0.0, scale=1.0, label=None):
    ax.errorbar([g[a][1] * scale for a in arms], [y + dy for y in ys], xerr=[g[a][2] * scale for a in arms], fmt=marker,
                color=color, ms=6, lw=1.6, capsize=0, label=label)  # fmt: skip


def make(tset, suffix, desc):
    # --- overview: solve rate, and the composite rating with / without the snippet in context
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), sharey=True)
    dots(axes[0], gain(tasks, list(tasks), "solved"), SOLVE, scale=100)
    style(axes[0], "solve rate")
    dots(axes[1], gain(tasks, tset, "ctx_composite"), CTX)
    style(axes[1], "rating, snippet in context")
    dots(axes[2], gain(tasks, tset, "noctx_composite"), NOCTX, "^")
    style(axes[2], "rating, snippet removed")
    lim = max(abs(v) for ax in axes[1:] for v in ax.get_xlim())
    for ax in axes[1:]:
        ax.set_xlim(-lim, lim)
        ax.set_xlabel("self-reported gain (+ is better)", color=MUTED)
    axes[0].set_xlabel(f"gain (pp), {len(tasks)} tasks", color=MUTED)
    axes[0].set_yticks(ys, [LABEL[a] for a in arms], color=INK)
    fig.suptitle(f"Gain over the no-snippet arm, mean ± SEM. Ratings: {desc}",
                 color=INK, fontsize=12.5, x=0.01, ha="left")  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"2026.12.04_ab_overview{suffix}.png", dpi=150, facecolor="white")

    # --- per item
    fig, axes = plt.subplots(1, 4, figsize=(12, 4.8), sharey=True)
    for ax, item in zip(axes, ITEMS):
        dots(ax, gain(tasks, tset, f"ctx_{item}"), CTX, "o", 0.16, label="rated with snippet in context")
        dots(ax, gain(tasks, tset, f"noctx_{item}"), NOCTX, "^", -0.16, label="rated with snippet removed")
        style(ax, f"{item} ({'↓' if SIGN[item] < 0 else '↑'} better)")
        ax.set_xlabel("gain (rating points)", color=MUTED)
    axes[0].set_yticks(ys, [LABEL[a] for a in arms], color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=2, frameon=False, fontsize=11.5)
    fig.suptitle(f"Rating gain over the no-snippet arm, mean ± SEM, {desc}",
                 color=INK, fontsize=12.5, x=0.01, ha="left")  # fmt: skip
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(FIGS / f"2026.12.04_ab_items{suffix}.png", dpi=150, facecolor="white")
    plt.close("all")


make(uns, "", f"the {len(uns)} tasks unsolved in every arm")
make(list(tasks), "_all70", f"all {len(tasks)} tasks, solved or not")
print("ok")
