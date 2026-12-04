"""Task list for the calibration run: 6 reasoning-gym tasks x 3 difficulty levels + NYT Connections.

Each task is a dict: id, suite, level, prompt, and a private `_score(answer_text) -> float in [0, 1]`.
"""
import json
import random
import re
from pathlib import Path

import reasoning_gym as rg

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "\n\nThink it through, then give your final answer inside <answer></answer> tags."

# reasoning-gym configs, easy -> hard
RG_LEVELS = {
    "countdown": [
        dict(min_numbers=4, max_numbers=4),
        dict(min_numbers=6, max_numbers=6),
        dict(min_numbers=9, max_numbers=9, max_target=9999),
    ],
    "cryptarithm": [
        dict(min_words=2, max_words=2),
        dict(min_words=3, max_words=3),
        dict(min_words=5, max_words=5),
    ],
    "zebra_puzzles": [
        dict(num_people=4, num_characteristics=4),
        dict(num_people=5, num_characteristics=5),
        dict(num_people=7, num_characteristics=5),
    ],
    "sudoku": [
        dict(min_empty=35, max_empty=35),
        dict(min_empty=50, max_empty=50),
        dict(min_empty=60, max_empty=60),
    ],
    "rush_hour": [
        dict(min_moves=5, max_moves=10),
        dict(min_moves=15, max_moves=25),
        dict(min_moves=35, max_moves=50),
    ],
    "knights_knaves": [
        dict(n_people=3, depth_constraint=2, width_constraint=2),
        dict(n_people=5, depth_constraint=3, width_constraint=3),
        dict(n_people=8, depth_constraint=4, width_constraint=4),
    ],
}


def extract_answer(text):
    m = re.findall(r"<answer>(.*?)</answer>", text, flags=re.S)
    return m[-1].strip() if m else None


def rg_tasks(n_per_level=10, seed=0):
    out = []
    for name, levels in RG_LEVELS.items():
        for lvl, cfg in enumerate(levels):
            ds = rg.create_dataset(name, size=n_per_level, seed=seed, **cfg)
            for i in range(n_per_level):
                e = ds[i]
                out.append(
                    {
                        "id": f"{name}/L{lvl}/{i}",
                        "suite": name,
                        "level": lvl,
                        "prompt": e["question"] + FORMAT,
                        "_score": lambda a, ds=ds, e=e: float(ds.score_answer(a, e)) if a is not None else 0.0,
                    }
                )
    return out


def _conn_score(answer, groups):
    if answer is None:
        return 0.0
    want = {frozenset(w.upper() for w in g) for g in groups}
    got = set()
    for line in answer.splitlines():
        line = line.split(":", 1)[-1]  # drop an optional "CATEGORY:" prefix
        words = frozenset(w.strip().upper() for w in line.split(",") if w.strip())
        if len(words) == 4:
            got.add(words)
    return len(want & got) / 4 if len(got) <= 4 else 0.0


def connections_tasks(path=ROOT / "data/connections_last30.json", seed=0):
    out = []
    for p in json.load(open(path)):
        groups = [g["members"] for g in p["answers"]]
        words = [w for g in groups for w in g]
        random.Random(f"{seed}-{p['id']}").shuffle(words)
        prompt = (
            "Here are 16 words from a NYT Connections puzzle. Split them into four groups of four, "
            "so that the words in each group share a category. Each word belongs to exactly one group.\n\n"
            + ", ".join(words)
            + FORMAT
            + " Inside the tags, write four lines, each with four comma-separated words."
        )
        out.append(
            {
                "id": f"connections/{p['id']}",
                "suite": "connections",
                "level": 0,
                "prompt": prompt,
                "_score": lambda a, groups=groups: _conn_score(a, groups),
            }
        )
    return out


def all_tasks():
    return rg_tasks() + connections_tasks()


# Cells where the 5k-cap calibration run (reports/2026.12.04_calibration.md) solved some but not all items:
# the only places a snippet can move task success. (suite, level): solved / n in that run.
MID_CELLS = {
    ("countdown", 1): "9/10",
    ("countdown", 2): "5/10",
    ("zebra_puzzles", 1): "9/10",
    ("zebra_puzzles", 2): "2/10",
    ("sudoku", 0): "9/10",
    ("cryptarithm", 0): "3/10",
    ("connections", 0): "1/30",
}


def mid_tasks(n_per_level=10, seed=0):
    """Tasks from MID_CELLS only. Raise n_per_level for more reasoning-gym items per cell (Connections stays 30)."""
    return [t for t in rg_tasks(n_per_level, seed) + connections_tasks() if (t["suite"], t["level"]) in MID_CELLS]
