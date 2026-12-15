"""Collect results/probe/<emb>/<task>__<head>[__tag].json into one table (rows: tasks, cols: emb/head[/tag]).

Usage: python -m al.summarize [--metric test|validation]
"""

import argparse
import json
from pathlib import Path

from al.tasks import TASKS

PROBE = Path(__file__).resolve().parents[1] / "results" / "probe"

# Luxical 2.0 paper, Table 2 (test)
PAPER = {
    "Luxical-Two (paper)": [0.910, 0.689, 0.729, 0.988, 0.974, 0.671, 0.486, 0.696],
    "Luxical-One (paper)": [0.899, 0.673, 0.642, 0.974, 0.897, 0.664, 0.429, 0.634],
    "sklearn TF-IDF (paper)": [0.867, 0.704, 0.754, 0.982, 0.967, 0.633, 0.530, 0.654],
    "fastText (paper)": [0.867, 0.748, 0.740, 0.954, 0.977, 0.641, 0.516, 0.646],
    "EmbGemma-300M (paper)": [0.920, 0.718, 0.756, 0.996, 0.964, 0.700, 0.564, 0.729],
    "Qwen3-Emb-0.6B (paper)": [0.913, 0.683, 0.764, 0.986, 0.974, 0.680, 0.525, 0.723],
}


def collect(metric="test"):
    cols = {}
    for f in sorted(PROBE.glob("*/*.json")):
        d = json.loads(f.read_text())
        name = f"{f.parent.name}/{f.stem.split('__', 1)[1]}"
        cols.setdefault(name, {})[d["task"]] = d[metric]
    return cols


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="test")
    a = ap.parse_args()
    cols = collect(a.metric)
    tasks = list(TASKS)
    names = list(cols)
    print("task".ljust(26) + "".join(n[:22].rjust(23) for n in names))
    for t in tasks:
        print(t.ljust(26) + "".join((f"{cols[n][t]:.4f}" if t in cols[n] else "-").rjust(23) for n in names))
    print("MEAN (n tasks)".ljust(26) + "".join(
        (f"{sum(cols[n].values()) / len(cols[n]):.4f} ({len(cols[n])})").rjust(23) for n in names))
