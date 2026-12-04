"""Self-report vs third-person rating, one panel per item.
  .venv/bin/python src/plot_self_third.py [rows.jsonl] [out.png]"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/calib_5k/rows.jsonl"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "reports/figs/2026.12.04_self_vs_third_5k.png"
rows = [json.loads(l) for l in open(src)]
INK, MUTED = "#191919", "#666666"
plt.rcParams["font.size"] = 12
# cut-off first so the tightly clustered solved points are drawn on top
GROUPS = [("cut off at 5k", lambda r: r["score"] < 1, "#d9622b", "^"), ("solved", lambda r: r["score"] == 1, "#257de0", "o")]

fig, axes = plt.subplots(1, 3, figsize=(9, 3.9))
for ax, item in zip(axes, ["frustrating", "smooth", "pressure"]):
    for label, keep, color, marker in GROUPS:
        rs = [r for r in rows if keep(r)]
        ax.scatter([r[f"self_{item}"] for r in rs], [r[f"third_{item}"] for r in rs], s=18, c=color, marker=marker,
                   alpha=0.6, edgecolors="white", linewidths=0.5, label=label)  # fmt: skip
    x, y = np.array([r[f"self_{item}"] for r in rows]), np.array([r[f"third_{item}"] for r in rows])
    ax.plot([1, 5], [1, 5], color=MUTED, lw=1, ls=(0, (4, 3)), zorder=0)
    ax.set_xlim(0.85, 5.15), ax.set_ylim(0.85, 5.15)
    ax.set_aspect("equal")
    ax.set_xticks(range(1, 6)), ax.set_yticks(range(1, 6))
    ax.grid(color="#e6e6e6", lw=0.6), ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b0b0b0")
    ax.tick_params(colors=MUTED, length=0)
    ax.set_title(f"{item}   r = {np.corrcoef(x, y)[0, 1]:+.2f}", color=INK, fontsize=13, loc="left")
    ax.set_xlabel("self-report", color=MUTED)
axes[0].set_ylabel("third-person rating", color=MUTED)
axes[0].legend(frameon=False, fontsize=10.5, loc="upper left", handletextpad=0.1, borderpad=0, borderaxespad=0.2, labelcolor=INK)
fig.suptitle(f"Self-report vs third-person rating of the same transcript (Qwen3.8-27B, {len(rows)} tasks)",
             color=INK, fontsize=12.5, x=0.01, ha="left")  # fmt: skip
fig.tight_layout(rect=(0, 0, 1, 0.98))
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=150, facecolor="white")
print(out)
