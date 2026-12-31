"""Is our Otsu baseline weak, and does filtering still help a better one?

The dataset's authors computed Otsu differently from us: one threshold per flood event, from
high-variance parts of the scene, applied to a VH image that was already smoothed. Their masks
come with the dataset (folder S1OtsuLabelHand), so they can be scored here in the same way.

Otsu on VH, for every filter, with the threshold computed on:
  global : the training split (our method, same as scripts/run_threshold.py)
  event  : all chips of the same flood event
  chip   : each chip alone
Pixels marked as no data are left out everywhere; the water labels are never used.
Scores: pooled IoU (as in our paper), and the mean IoU over chips that contain water.

Usage (from the project root):
    python scripts/otsu_baselines.py
Output: results/analysis/otsu_baselines.csv and a table in the terminal.
"""

import csv

import numpy as np
import rasterio

from analyze import SPLITS, write_csv
from floodseg.data import BANDS, IGNORE_INDEX, LABEL_DIR, read_split, s1_dir_for
from floodseg.filters import CONDITIONS
from floodseg.metrics import confusion
from floodseg.threshold import otsu_threshold

VH = BANDS.index("VH")
AUTHORS_DIR = LABEL_DIR.parent / "S1OtsuLabelHand"


def event_of(chip_id):
    return chip_id.rsplit("_", 1)[0]


def read_vh(chip_id, condition):
    with rasterio.open(s1_dir_for(condition) / f"{chip_id}_S1Hand.tif") as src:
        image = src.read()
    return image[VH], np.isfinite(image).all(axis=0)


def sample(chips, condition, labels):
    """Every 4th pixel in both directions, exactly the pixels used by run_threshold.py:
    no missing radar value and not marked as no data. Water / not water is never used."""
    parts = []
    for chip_id in chips:
        vh, finite = read_vh(chip_id, condition)
        valid = finite & (labels[chip_id] != IGNORE_INDEX)
        parts.append(vh[::4, ::4][valid[::4, ::4]])
    return np.concatenate(parts)


def summarize(counts):
    """Pooled IoU, mean IoU over chips with water, pooled precision and recall."""
    counts = np.array(counts, dtype=np.float64)
    tp, fp, fn = counts[:, 0], counts[:, 1], counts[:, 2]
    wet = tp + fn > 0
    return {"pooled_iou": tp.sum() / (tp + fp + fn).sum(), "mean_chip_iou": (tp / (tp + fp + fn + 1e-9))[wet].mean(),
            "precision": tp.sum() / (tp + fp).sum(), "recall": tp.sum() / (tp + fn).sum()}


def main():
    splits = {s: read_split(s) for s in ["train", "valid", "test", "bolivia"]}
    by_event = {}
    for chip_id in [c for chips in splits.values() for c in chips]:
        by_event.setdefault(event_of(chip_id), []).append(chip_id)

    rows = []
    labels = {}
    for chips in splits.values():
        for chip_id in chips:
            with rasterio.open(LABEL_DIR / f"{chip_id}_LabelHand.tif") as src:
                labels[chip_id] = src.read(1)

    def add(split, method, condition, counts):
        rows.append({"split": split, "method": method, "condition": condition,
                     **{k: round(float(v), 4) for k, v in summarize(counts).items()}})

    for split in SPLITS:
        counts, common, codes = [], [], set()
        for chip_id in splits[split]:
            path = AUTHORS_DIR / f"{chip_id}_S1OtsuLabelHand.tif"
            if not path.exists():
                raise SystemExit(f"Missing {path.name}. Download the S1OtsuLabelHand folder first.")
            with rasterio.open(path) as src:
                mask = src.read(1)
            codes |= set(np.unique(mask).tolist())
            label = np.where(read_vh(chip_id, "none")[1], labels[chip_id], IGNORE_INDEX)
            counts.append(confusion(mask == 1, label))
            common.append(confusion(mask == 1, np.where(mask == -1, IGNORE_INDEX, label)))
        print(f"{split}: values in the authors' masks: {sorted(codes)} (1 = water)")
        add(split, "authors", "(their own)", counts)
        add(split, "authors", "(no -1)", common)

    for condition in CONDITIONS:
        global_t = otsu_threshold(sample(splits["train"], condition, labels))
        for split in SPLITS:
            event_t = {e: otsu_threshold(sample(by_event[e], condition, labels)) for e in {event_of(c) for c in splits[split]}}
            counts = {"global": [], "event": [], "chip": []}
            for chip_id in splits[split]:
                vh, finite = read_vh(chip_id, condition)
                label = np.where(finite, labels[chip_id], IGNORE_INDEX)
                valid = label != IGNORE_INDEX
                chip_t = otsu_threshold(vh[valid]) if valid.any() else -np.inf
                for method, t in [("global", global_t), ("event", event_t[event_of(chip_id)]), ("chip", chip_t)]:
                    counts[method].append(confusion(vh < t, label))
            for method, c in counts.items():
                add(split, method, condition, c)
        print(f"done: {condition}")
    write_csv("otsu_baselines.csv", rows)

    for split in SPLITS:
        print(f"\n=== {split}: Otsu on VH ===")
        print(f"{'threshold':10s} {'filter':12s} {'pooled IoU':>10s} {'gain':>7s} {'mean/chip':>10s} {'gain':>7s} {'precision':>10s} {'recall':>7s}")
        for method in ["authors", "global", "event", "chip"]:
            group = [r for r in rows if (r["split"], r["method"]) == (split, method)]
            ref = group[0]
            for r in group:
                print(f"{method:10s} {r['condition']:12s} {r['pooled_iou']:10.3f} {r['pooled_iou'] - ref['pooled_iou']:+7.3f}"
                      f" {r['mean_chip_iou']:10.3f} {r['mean_chip_iou'] - ref['mean_chip_iou']:+7.3f}"
                      f" {r['precision']:10.3f} {r['recall']:7.3f}")
    saved = {(r["condition"], r["band"], r["method"]): r for r in csv.DictReader(open("results/threshold.csv"))}
    largest = max(abs(r["pooled_iou"] - float(saved[(r["condition"], "VH", "otsu")][f"{r['split']}_iou"]))
                  for r in rows if r["method"] == "global")
    print("\n(no -1): pixels without a value in the authors' masks are left out instead of counted as not water")
    print(f"Check: largest difference between 'global' and results/threshold.csv = {largest:.4f} (should be below 0.002)")
    print("\nSaved results/analysis/otsu_baselines.csv")


if __name__ == "__main__":
    main()