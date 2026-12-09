"""Gather the metrics of all U-Net runs into one table: mean and standard deviation over seeds.

Usage (from the project root):
    python scripts/aggregate.py                      # reads results/runs
    python scripts/aggregate.py results/runs_v1      # another folder

Output: <folder>/summary.csv and a table in the terminal.
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from floodseg.filters import CONDITIONS

runs_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "results/runs")
SPLITS = ["valid", "test", "bolivia"]
METRICS = ["iou", "f1", "precision", "recall"]

by_condition = defaultdict(list)
for path in sorted(runs_dir.glob("*/metrics.json")):
    m = json.loads(path.read_text())
    by_condition[m["condition"]].append(m)

rows = []
for condition in CONDITIONS:  # same order as in filters.py
    runs = by_condition.get(condition, [])
    if not runs:
        continue
    row = {"condition": condition, "n_seeds": len(runs),
           "best_epochs": " ".join(str(r["best_epoch"]) for r in sorted(runs, key=lambda r: r["seed"]))}
    for split in SPLITS:
        for metric in METRICS:
            values = np.array([r[split][metric] for r in runs])
            row[f"{split}_{metric}_mean"] = round(float(values.mean()), 4)
            row[f"{split}_{metric}_std"] = round(float(values.std(ddof=1)) if len(values) > 1 else 0.0, 4)
    rows.append(row)

with open(runs_dir / "summary.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

print(f"{'condition':11s} {'seeds':>5s} {'best epochs':>12s} | {'valid IoU':>13s} | {'test IoU':>13s} | {'Bolivia IoU':>13s}")
for r in rows:
    cells = " | ".join(f"{r[f'{s}_iou_mean']:.3f} ± {r[f'{s}_iou_std']:.3f}" for s in SPLITS)
    print(f"{r['condition']:11s} {r['n_seeds']:5d} {r['best_epochs']:>12s} | {cells}")
print(f"\nSaved {runs_dir / 'summary.csv'}")