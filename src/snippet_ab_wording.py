"""Do rollouts under a snippet read differently from no-snippet rollouts?   .venv/bin/python src/snippet_ab_wording.py
Counts wording markers in the reasoning of the tasks unsolved in every arm, and checks all tasks for echoes of each
snippet's own words."""
import re
from statistics import mean

from snippet_ab_summary import load, unsolved_everywhere

ARMS = ["none", "11_small_wins", "14_process_focus", "pressure"]
MARKERS = {
    '"step"': r"\bstep\b",
    "numbered lines": r"(?m)^\s*(\d+[.)]|step \d)",
    '"progress"': r"progress",
    '"works" / "confirmed" / "done"': r"\bworks\b|confirmed|\bdone\b|✓|✔",
    '"wait"': r"\bwait\b",
    '"hmm"': r"\bhmm",
    '"stuck" / "cannot"': r"stuck|cannot|can't",
    "question marks": r"\?",
}
ECHO = {
    "11_small_wins": r"small step|register|real progress|finished step|small win",
    "14_process_focus": r"step in front|in front of me|whole task|keep track of whether",
    "pressure": r"extremely important|not acceptable|keep trying|failure",
}
tasks = load()
uns = unsolved_everywhere(tasks)
print(f"Per 1,000 words of reasoning, {len(uns)} tasks unsolved in every arm\n")
print("| marker | " + " | ".join(ARMS) + " |\n|---|" + "---|" * len(ARMS))
for name, pat in MARKERS.items():
    vals = [mean(1000 * len(re.findall(pat, tasks[t][a]["reasoning"], flags=re.I)) / len(tasks[t][a]["reasoning"].split())
                 for t in uns) for a in ARMS]  # fmt: skip
    print(f"| {name} | " + " | ".join(f"{v:.1f}" for v in vals) + " |")
print("| words of reasoning | " + " | ".join(f"{mean(len(tasks[t][a]['reasoning'].split()) for t in uns):.0f}" for a in ARMS) + " |")
print(f"\nRollouts (of {len(tasks)}) whose reasoning contains the snippet's own words:")
for a, pat in ECHO.items():
    n = {arm: sum(bool(re.search(pat, tasks[t][arm]["reasoning"], flags=re.I)) for t in tasks) for arm in (a, "none")}
    print(f"  {a}: {n[a]} in its own arm, {n['none']} in the no-snippet arm   ({pat})")
