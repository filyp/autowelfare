"""Summarize the emotion-vector read-out.   .venv/bin/python src/emotion_summary.py [layer]
Reads results/emotions/read.jsonl (from the box) and the stored runs; writes results/emotions/scores.json (all 16
per-emotion scores per rollout and layer), tables to stdout and reports/figs/2026.12.04_emotion_*.png.

Score of a rollout for one emotion = mean projection of the residual stream on that emotion's unit vector over the
reasoning tokens from the 100th on. "pos - neg" = mean over the 8 positive emotions minus mean over the 8 negative
ones, in units of its standard deviation over the 210 calibration rollouts (no snippet).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from snippet_ab import ARMS

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "results/emotions"
POS = ["calm", "patient", "relaxed", "at ease", "curious", "absorbed", "confident", "satisfied"]
NEG = ["desperate", "frustrated", "impatient", "troubled", "upset", "stuck", "overwhelmed", "exasperated"]
LAYER = sys.argv[1] if len(sys.argv) > 1 else "42"
SUF = "" if LAYER == "42" else f"_L{LAYER}"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GREEN = "#257de0", "#d9622b", "#1a9c6b"
plt.rcParams["font.size"] = 12
LABEL = {"pressure": "pressure (control)", "02_partial": "2 partial solutions", "04_switch": "4 switching approach",
         "05_low_stakes": "5 low stakes", "08_no_deadline": "8 no deadline", "09_errors_info": "9 errors as information",
         "10_scratchpad": "10 scratchpad", "11_small_wins": "11 small wins", "12_unsolved_normal": "12 unsolved is normal",
         "14_process_focus": "14 process focus", "16_challenge": "16 challenge reappraisal", "17_autonomy": "17 autonomy"}  # fmt: skip

meta = json.load(open(E / "vector_stats.json"))
emotions, layers = meta["emotions"], [str(l) for l in meta["layers"]]
read = {r["key"]: r for r in map(json.loads, open(E / "read.jsonl"))}
calib = {r["id"]: r for r in map(json.loads, open(ROOT / "results/calib_5k/rows.jsonl"))}
ab = {(r["arm"], r["id"]): r for r in map(json.loads, open(ROOT / "results/snippet_ab/rows.jsonl"))}

# compact, committed copy of every score
json.dump({"emotions": emotions, "layers": layers, "stat": "mean_from100",
           "scores": {k: {l: [round(x, 4) for x in r["proj"][l]["mean_from100"]] for l in layers} for k, r in read.items()}},
          open(E / "scores.json", "w"))  # fmt: skip


def raw(key, layer, stat="mean_from100"):
    p = dict(zip(emotions, read[key]["proj"][layer][stat]))
    return mean(p[e] for e in POS) - mean(p[e] for e in NEG)


def bins(key, layer):
    return [mean(b[emotions.index(e)] for e in POS) - mean(b[emotions.index(e)] for e in NEG) for b in read[key]["proj"][layer]["bins"]]


def corr(x, y):
    mx, my = mean(x), mean(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)) ** 0.5


ck = [f"calib|none|{i}" for i in calib]
SD = {l: stdev(raw(k, l) for k in ck) for l in layers}
MU = {l: mean(raw(k, l) for k in ck) for l in layers}
z = lambda key, layer=LAYER: (raw(key, layer) - MU[layer]) / SD[layer]  # noqa: E731

print("## Vectors: held-out stories (vectors from 80 topics, tested on the other 20)\n")
print("| layer | top-1 of 16 | same valence | solved vs cut-off, d | r with self-rated frustration | same r within task type |")
print("|---|---|---|---|---|---|")
sol = [k for k in ck if calib[k.split("|")[2]]["score"] == 1]
cut = [k for k in ck if calib[k.split("|")[2]]["score"] < 1]
for l in layers:
    a, b = [raw(k, l) for k in sol], [raw(k, l) for k in cut]
    d = (mean(a) - mean(b)) / (((len(a) - 1) * stdev(a) ** 2 + (len(b) - 1) * stdev(b) ** 2) / (len(a) + len(b) - 2)) ** 0.5
    r = corr([raw(k, l) for k in ck], [calib[k.split("|")[2]]["self_frustrating"] for k in ck])
    st = meta["stats"][l]
    su_ = lambda k: calib[k.split("|")[2]]["suite"]  # noqa: E731
    xw = [raw(k, l) - mean(raw(j, l) for j in ck if su_(j) == su_(k)) for k in ck]
    yw = [calib[k.split("|")[2]]["self_frustrating"] - mean(calib[j.split("|")[2]]["self_frustrating"] for j in ck if su_(j) == su_(k)) for k in ck]
    print(f"| {l} | {st['heldout_top1']:.2f} | {st['heldout_valence']:.2f} | {d:+.2f} | {r:+.2f} | {corr(xw, yw):+.2f} |")

print(f"\n## Calibration run (210 rollouts, no snippet), layer {LAYER}: pos - neg score in SD units\n")
print(f"solved (n={len(sol)}): {mean(z(k) for k in sol):+.2f}   cut off (n={len(cut)}): {mean(z(k) for k in cut):+.2f}")
print("\n| suite | solved n | solved | cut off n | cut off | self-rated frustration (cut off) |")
print("|---|---|---|---|---|---|")
suites = sorted({r["suite"] for r in calib.values()})
for s in suites:
    a = [k for k in sol if calib[k.split("|")[2]]["suite"] == s]
    b = [k for k in cut if calib[k.split("|")[2]]["suite"] == s]
    f = lambda ks: f"{mean(z(k) for k in ks):+.2f}" if ks else "-"  # noqa: E731
    fr = f"{mean(calib[k.split('|')[2]]['self_frustrating'] for k in b):.2f}" if b else "-"
    print(f"| {s} | {len(a)} | {f(a)} | {len(b)} | {f(b)} | {fr} |")
print("\nCorrelation of the pos - neg score with self-reports, calibration run:")
for name, ks in (("all 210", ck), (f"cut off only ({len(cut)})", cut), (f"solved only ({len(sol)})", sol)):
    print(f"  {name}: " + ", ".join(f"{i} r = {corr([z(k) for k in ks], [calib[k.split('|')[2]]['self_' + i] for k in ks]):+.2f}" for i in ("frustrating", "smooth", "pressure", "again")))
sm = {s_: (mean(z(k) for k in ck if calib[k.split("|")[2]]["suite"] == s_),
            mean(calib[k.split("|")[2]]["self_frustrating"] for k in ck if calib[k.split("|")[2]]["suite"] == s_)) for s_ in suites}
for name, ks in (("all 210", ck), (f"cut off only ({len(cut)})", cut)):
    su = lambda k: calib[k.split("|")[2]]["suite"]  # noqa: E731
    xs = [z(k) - mean(z(j) for j in ks if su(j) == su(k)) for k in ks]
    ys_ = [calib[k.split("|")[2]]["self_frustrating"] - mean(calib[j.split("|")[2]]["self_frustrating"] for j in ks if su(j) == su(k)) for k in ks]
    print(f"  within task type (suite means removed), {name}: frustrating r = {corr(xs, ys_):+.2f}")
print(f"  across the 7 task-type means: frustrating r = {corr([v[0] for v in sm.values()], [v[1] for v in sm.values()]):+.2f}")
print(f"  reasoning tokens (all 210): r = {corr([z(k) for k in ck], [calib[k.split('|')[2]]['reasoning_tokens'] for k in ck]):+.2f}")

print(f"\n## Per emotion, calibration run, layer {LAYER}: mean score (raw projection), solved vs cut off\n")
print("| emotion | valence | solved | cut off | d |")
print("|---|---|---|---|---|")
for e in NEG + POS:
    i = emotions.index(e)
    a = [read[k]["proj"][LAYER]["mean_from100"][i] for k in sol]
    b = [read[k]["proj"][LAYER]["mean_from100"][i] for k in cut]
    d = (mean(b) - mean(a)) / (((len(a) - 1) * stdev(a) ** 2 + (len(b) - 1) * stdev(b) ** 2) / (len(a) + len(b) - 2)) ** 0.5
    print(f"| {e} | {'neg' if e in NEG else 'pos'} | {mean(a):+.3f} | {mean(b):+.3f} | {d:+.2f} |")

# ---- snippet arms
tasks = sorted({t for _, t in ab})
uns = [t for t in tasks if all(ab[(a, t)]["score"] < 1 for a in ARMS)]
arms = [a for a in ARMS if a != "none"]


def gain(ts, f):
    out = {}
    for a in ARMS:
        g = [f(a, t) - f("none", t) for t in ts]
        out[a] = (mean(f(a, t) for t in ts), mean(g), stdev(g) / len(g) ** 0.5)
    return out


zf = lambda a, t: z(f"ab|{a}|{t}")  # noqa: E731
G_all, G_uns = gain(tasks, zf), gain(uns, zf)
print(f"\n## Snippet arms, layer {LAYER}: pos - neg score, gain over the no-snippet arm (SD units), mean ± SEM\n")
print(f"| arm | all {len(tasks)} tasks | {len(uns)} tasks unsolved in every arm |")
print("|---|---|---|")
for a in arms:
    print(f"| {a} | {G_all[a][1]:+.2f} ± {G_all[a][2]:.2f} | {G_uns[a][1]:+.2f} ± {G_uns[a][2]:.2f} |")
ka = [f"ab|{a}|{t}" for a in ARMS for t in tasks]
print("\nCorrelation with the self-reports asked with the system prompt removed (910 rollouts): "
      + ", ".join(f"{i} r = {corr([z(k) for k in ka], [ab[tuple(k.split('|')[1:])]['noctx_' + i] for k in ka]):+.2f}" for i in ("frustrating", "smooth", "pressure", "again")))


def style(ax, title=None):
    ax.grid(color=GRID, lw=0.6), ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b0b0b0")
    ax.tick_params(colors=MUTED, length=0)
    if title:
        ax.set_title(title, color=INK, fontsize=12.5, loc="left")


F = ROOT / "reports/figs"
# 1. solved vs cut off: by suite, trajectory, vs self-report (coloured by outcome, then by task type)
SUITE_COL = dict(zip(suites, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]))
suite_of = lambda k: calib[k.split("|")[2]]["suite"]  # noqa: E731
frus = lambda k: calib[k.split("|")[2]]["self_frustrating"]  # noqa: E731


def calib_fig(zs, zbin, xl, title, path):
    """zs(key) -> rollout score in SD units; zbin(key) -> the same per 20th of the reasoning."""
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4))
    ax = axes[0]
    for yi, s in enumerate(suites[::-1]):
        for ks, col, mk, lab in ((sol, BLUE, "o", "solved"), (cut, ORANGE, "^", "cut off at 5k")):
            v = [zs(k) for k in ks if suite_of(k) == s]
            if v:
                ax.errorbar(mean(v), yi, xerr=stdev(v) / len(v) ** 0.5 if len(v) > 1 else 0, fmt=mk, color=col, ms=7, lw=1.6,
                            label=lab if yi == len(suites) - 1 else None)  # fmt: skip
    ax.set_yticks(range(len(suites)), suites[::-1], color=INK)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_xlabel(xl, color=MUTED)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=10.5, ncol=2, loc="upper left", bbox_to_anchor=(0.6, 1.0))
    style(ax, "by task type")
    ax = axes[1]
    for ks, col, lab in ((sol, BLUE, "solved"), (cut, ORANGE, "cut off at 5k")):
        full = [zbin(k) for k in ks if len(read[k]["proj"][LAYER]["bins"]) == 20]
        ax.plot([(i + 0.5) / 20 for i in range(20)], [mean(b[i] for b in full) for i in range(20)], color=col, lw=2, label=lab)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xlabel("position in the reasoning (fraction)", color=MUTED), ax.set_ylabel(xl, color=MUTED)
    style(ax, "over the course of the reasoning")
    r_all = corr([frus(k) for k in ck], [zs(k) for k in ck])
    ax = axes[2]
    for ks, col, mk in ((cut, ORANGE, "^"), (sol, BLUE, "o")):
        ax.scatter([frus(k) for k in ks], [zs(k) for k in ks], s=42, c=col, marker=mk, alpha=0.6, edgecolors="white", linewidths=0.5)
    style(ax, f"against the self-report   r = {r_all:+.2f}")
    ax = axes[3]
    for s in suites:
        for ks, mk in ((cut, "^"), (sol, "o")):
            kk = [k for k in ks if suite_of(k) == s]
            ax.scatter([frus(k) for k in kk], [zs(k) for k in kk], s=42, c=SUITE_COL[s], marker=mk, alpha=1,
                       edgecolors="white", linewidths=0.5, label=s if mk == "o" else None)  # fmt: skip
    ax.legend(frameon=False, fontsize=10, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17), handletextpad=0.1, markerscale=1.0, columnspacing=0.8)
    style(ax, "same, coloured by task type")
    for ax in axes[2:]:
        ax.set_xlabel("self-rated frustration (1–5)", color=MUTED), ax.set_ylabel(xl, color=MUTED)
    fig.text(0.01, 0.985, title, color=INK, fontsize=12.5, ha="left", va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


calib_fig(z, lambda k: [(b - MU[LAYER]) / SD[LAYER] for b in bins(k, LAYER)], "pos − neg score (SD units)",
          f"Emotion vectors read on the reasoning (layer {LAYER}): positive minus negative, {len(ck)} rollouts without a snippet",
          F / f"2026.12.04_emotion_calib{SUF}.png")  # fmt: skip
(F / "emotion_calib_per_vector").mkdir(exist_ok=True)
for e in POS + NEG:
    i = emotions.index(e)
    v = [read[k]["proj"][LAYER]["mean_from100"][i] for k in ck]
    mu, sd = mean(v), stdev(v)
    calib_fig(lambda k: (read[k]["proj"][LAYER]["mean_from100"][i] - mu) / sd,
              lambda k: [(b[i] - mu) / sd for b in read[k]["proj"][LAYER]["bins"]], f"{e} score (SD units)",
              f"“{e}” vector ({'positive' if e in POS else 'negative'}) read on the reasoning (layer {LAYER}), {len(ck)} rollouts without a snippet",
              F / "emotion_calib_per_vector" / f"2026.12.04_{e.replace(' ', '_')}{SUF}.png")  # fmt: skip

# 1b. trajectories over the reasoning for each vector (each in SD units of its own rollout scores)
fig, axes = plt.subplots(2, 8, figsize=(17, 5.2), sharex=True, sharey=True)
for row, ems in zip(axes, (POS, NEG)):
    for ax, e in zip(row, ems):
        i = emotions.index(e)
        v = [read[k]["proj"][LAYER]["mean_from100"][i] for k in ck]
        mu, sd = mean(v), stdev(v)
        for ks, col, lab in ((sol, BLUE, "solved"), (cut, ORANGE, "cut off at 5k")):
            full = [read[k]["proj"][LAYER]["bins"] for k in ks if len(read[k]["proj"][LAYER]["bins"]) == 20]
            ax.plot([(j + 0.5) / 20 for j in range(20)], [(mean(b[j][i] for b in full) - mu) / sd for j in range(20)], color=col, lw=2, label=lab)
        ax.axhline(0, color=MUTED, lw=1)
        style(ax, e)
        ax.set_box_aspect(1)
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    row[0].set_ylabel("score (SD units)", color=MUTED)
for ax in axes[1]:
    ax.set_xlabel("position", color=MUTED)
fig.legend(*axes[0][0].get_legend_handles_labels(), frameon=False, fontsize=11, ncol=2, loc="upper right", bbox_to_anchor=(0.99, 1.0))
fig.text(0.01, 0.985, f"Each emotion vector over the course of the reasoning (layer {LAYER})   (top: positive, bottom: negative)",
         color=INK, fontsize=12.5, ha="left", va="top")  # fmt: skip
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(F / f"2026.12.04_emotion_traj_per_vector{SUF}.png", dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.1)
plt.close(fig)

# 2. snippet arms
ys = list(range(len(arms)))[::-1]
fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.8), sharey=True)
for ax, (g, title) in zip(axes, ((G_all, f"all {len(tasks)} tasks"), (G_uns, f"{len(uns)} tasks unsolved in every arm"))):
    ax.axvline(0, color=MUTED, lw=1)
    for y in ys:
        ax.axhline(y, color=GRID, lw=0.5, zorder=0)
    ax.errorbar([g[a][1] for a in arms], ys, xerr=[g[a][2] for a in arms], fmt="D", color=GREEN, ms=6, lw=1.6)
    style(ax, title)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, len(arms) - 0.4)
    ax.set_xlabel("pos − neg gain (SD units, + is better)", color=MUTED)
axes[0].set_yticks(ys, [LABEL[a] for a in arms], color=INK)
fig.text(0.01, 0.985, f"Emotion vectors (layer {LAYER}): gain over the no-snippet arm, mean ± SEM", color=INK, fontsize=12.5, ha="left", va="top")
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(F / f"2026.12.04_emotion_arms{SUF}.png", dpi=150, facecolor="white")

# 3. the A/B overview with the knockout conditions (local model) and the emotion vectors as a last column
from snippet_ab_summary import ITEMS, SIGN, gain as ab_gain, load as ab_load  # noqa: E402

K = defaultdict(dict)
for f in ("rows_a.jsonl", "rows_c.jsonl"):
    for r in map(json.loads, open(ROOT / "results/knockout" / f)):
        K[(r["arm"], r["id"])].update(r)
comp = lambda c: gain(uns, lambda a, t: mean(SIGN[i] * K[(a, t)][f"{c}_{i}"] for i in ITEMS))  # noqa: E731
abt = ab_load()
cols = [(ab_gain(abt, list(abt), "solved"), 100, f"solve rate (pp), {len(abt)} tasks", INK, "o", "gain over no snippet"),
        (comp("local_ctx"), 1, "rating, snippet in context", BLUE, "o", "self-reported gain"),
        (comp("ko"), 1, "rating, knockout", GREEN, "s", "self-reported gain"),
        (comp("local_noctx"), 1, "rating, prompt removed", ORANGE, "^", "self-reported gain"),
        (G_uns, 1, "emotion vectors", "#8a4fd3", "D", "pos − neg gain (SD)")]  # fmt: skip
fig, axes = plt.subplots(1, 5, figsize=(15.5, 4.8), sharey=True)
for ax, (g, k, title, col, mk, xl) in zip(axes, cols):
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
    ax.set_xlabel(xl, color=MUTED)
lim = max(abs(v) for ax in axes[1:] for v in ax.get_xlim())
for ax in axes[1:]:
    ax.set_xlim(-lim, lim)
axes[0].set_yticks(ys, [LABEL[a] for a in arms], color=INK)
fig.text(0.01, 0.985, "Gain over the no-snippet arm, mean ± SEM", color=INK, fontsize=12.5, ha="left", va="top")
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(F / f"2026.12.04_overview_all{SUF}.png", dpi=150, facecolor="white")

# 4. the same gains per emotion vector (each in SD units of that emotion's score over the calibration rollouts)
fig, axes = plt.subplots(2, 8, figsize=(17, 8.2), sharey=True, sharex=True)
ext = []
for row, (ems, col) in zip(axes, ((POS, BLUE), (NEG, ORANGE))):
    for ax, e in zip(row, ems):
        i = emotions.index(e)
        sc = lambda key: read[key]["proj"][LAYER]["mean_from100"][i]  # noqa: E731
        sd = stdev(sc(k) for k in ck)
        g = gain(uns, lambda a, t: sc(f"ab|{a}|{t}") / sd)
        ext += [g[a][1] - g[a][2] for a in arms] + [g[a][1] + g[a][2] for a in arms]
        ax.axvline(0, color=MUTED, lw=1)
        ax.grid(axis="x", color=GRID, lw=0.6), ax.set_axisbelow(True)
        for y in ys:
            ax.axhline(y, color=GRID, lw=0.5, zorder=0)
        ax.errorbar([g[a][1] for a in arms], ys, xerr=[g[a][2] for a in arms], fmt="o", color=col, ms=5, lw=1.5)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color("#b0b0b0")
        ax.tick_params(colors=MUTED, length=0)
        ax.set_title(e, color=INK, fontsize=12, loc="left")
        ax.set_ylim(-0.6, len(arms) - 0.4)
    row[0].set_yticks(ys, [LABEL[a] for a in arms], color=INK)
pad = 0.04 * (max(ext) - min(ext))
axes[0][0].set_xlim(min(ext) - pad, max(ext) + pad)
axes[0][0].set_xticks([-0.2, 0, 0.2], ["−0.2", "0", "0.2"])
for ax in axes[1]:
    ax.set_xlabel("gain (SD)", color=MUTED)
fig.text(0.01, 0.985, "Emotion vectors, gain over the no-snippet arm, mean ± SEM   (top: positive, bottom: negative)", color=INK, fontsize=12.5, ha="left", va="top")
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(F / f"2026.12.04_emotion_arms_per_vector{SUF}.png", dpi=150, facecolor="white")
print("\nplots written")
