"""Threshold baselines for every condition: Otsu (unsupervised) and best threshold (upper bound).

Both thresholds are fitted on the TRAINING split only, then applied unchanged to the
test split (same flood events) and to Bolivia (unseen flood event).

Usage (from the project root):
    python scripts/run_threshold.py
Output: results/threshold.csv and a table in the terminal.
"""

import csv

import numpy as np
import rasterio

from floodseg.data import BANDS, IGNORE_INDEX, LABEL_DIR, read_split, s1_dir_for
from floodseg.filters import CONDITIONS
from floodseg.metrics import confusion, scores
from floodseg.threshold import best_threshold, otsu_threshold


def load_pixels(split, condition, step=1):
    """All valid pixels of a split as (values (2, N) in dB, labels (N,)). step=4 keeps 1 pixel in 16."""
    values, labels = [], []
    for chip_id in read_split(split):
        with rasterio.open(s1_dir_for(condition) / f"{chip_id}_S1Hand.tif") as src:
            image = src.read()[:, ::step, ::step]
        with rasterio.open(LABEL_DIR / f"{chip_id}_LabelHand.tif") as src:
            label = src.read(1)[::step, ::step]
        valid = (label != IGNORE_INDEX) & np.isfinite(image).all(axis=0)
        values.append(image[:, valid])
        labels.append(label[valid])
    return np.concatenate(values, axis=1), np.concatenate(labels)


rows = []
for condition in CONDITIONS:
    train_x, train_y = load_pixels("train", condition, step=4)
    eval_data = {split: load_pixels(split, condition) for split in ["test", "bolivia"]}
    for b, band in enumerate(BANDS):
        thresholds = {
            "otsu": otsu_threshold(train_x[b]),
            "best": best_threshold(train_x[b], train_y == 1),
        }
        for method, t in thresholds.items():
            row = {"condition": condition, "band": band, "method": method, "threshold_db": round(t, 2)}
            for split, (x, y) in eval_data.items():
                for name, value in scores(confusion(x[b] < t, y)).items():
                    row[f"{split}_{name}"] = round(value, 4)
            rows.append(row)
    print(f"done: {condition}")

with open("results/threshold.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

print(f"\n{'condition':11s} {'band':4s} {'method':6s} {'thr dB':>7s} | {'test IoU':>8s} {'test F1':>7s}"
      f" | {'Bol. IoU':>8s} {'Bol. F1':>7s}")
for r in rows:
    print(f"{r['condition']:11s} {r['band']:4s} {r['method']:6s} {r['threshold_db']:7.2f} |"
          f" {r['test_iou']:8.3f} {r['test_f1']:7.3f} | {r['bolivia_iou']:8.3f} {r['bolivia_f1']:7.3f}")
print("\nSaved results/threshold.csv")