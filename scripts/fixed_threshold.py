"""Where does the threshold gain come from: smoother images or a moved threshold?

A filter changes the result in two ways: it changes the pixels, and it changes the threshold
fitted on the training split. Four combinations separate them:
  A  original image, original threshold    (= 'none')
  B  filtered image, original threshold    B - A = effect of the smoother image alone
  C  original image, filter's threshold    C - A = effect of the moved threshold alone
  D  filtered image, filter's threshold    D - A = total effect, as in the paper
The two single effects do not have to add up to the total.

Thresholds are read from results/threshold.csv (rounded to 0.01 dB), so A and D can differ
from that file in the last digits. The largest difference is printed as a check.

Usage (from the project root):
    python scripts/fixed_threshold.py
Output: results/analysis/fixed_threshold.csv and tables in the terminal.
"""

import csv

import numpy as np
import rasterio

from analyze import SPLITS, write_csv
from floodseg.data import BANDS, IGNORE_INDEX, LABEL_DIR, read_split, s1_dir_for
from floodseg.filters import CONDITIONS
from floodseg.metrics import confusion, scores

METHODS = ["otsu", "best"]


def main():
    saved = {(r["condition"], r["band"], r["method"]): r
             for r in csv.DictReader(open("results/threshold.csv"))}
    fitted = {key: float(r["threshold_db"]) for key, r in saved.items()}
    filters = [c for c in CONDITIONS if c != "none"]
    counts = {}  # (split, band, method, image condition, threshold condition) -> [TP, FP, FN, TN]
    for split in SPLITS:
        for condition in CONDITIONS:
            # original images: every threshold; filtered images: the original one and their own
            sources = list(CONDITIONS) if condition == "none" else ["none", condition]
            for chip_id in read_split(split):
                with rasterio.open(s1_dir_for(condition) / f"{chip_id}_S1Hand.tif") as src:
                    image = src.read()
                with rasterio.open(LABEL_DIR / f"{chip_id}_LabelHand.tif") as src:
                    label = src.read(1)
                valid = (label != IGNORE_INDEX) & np.isfinite(image).all(axis=0)
                for b, band in enumerate(BANDS):
                    for method in METHODS:
                        for source in sources:
                            water = image[b][valid] < fitted[(source, band, method)]
                            key = (split, band, method, condition, source)
                            counts[key] = counts.get(key, 0) + confusion(water, label[valid])
        print(f"done: {split}")

    rows, largest = [], 0.0
    for split in SPLITS:
        for band in BANDS:
            for method in METHODS:
                for c in filters:
                    parts = {"A": ("none", "none"), "B": (c, "none"), "C": ("none", c), "D": (c, c)}
                    s = {k: scores(counts[(split, band, method, *v)]) for k, v in parts.items()}
                    row = {"split": split, "band": band, "method": method, "condition": c,
                           "thr_none": fitted[("none", band, method)], "thr_filter": fitted[(c, band, method)]}
                    for k in parts:
                        for m in ["iou", "precision", "recall"]:
                            row[f"{k}_{m}"] = round(s[k][m], 4)
                    row["image_effect"] = round(s["B"]["iou"] - s["A"]["iou"], 4)
                    row["threshold_effect"] = round(s["C"]["iou"] - s["A"]["iou"], 4)
                    row["total_effect"] = round(s["D"]["iou"] - s["A"]["iou"], 4)
                    rows.append(row)
                    for k, name in [("A", "none"), ("D", c)]:
                        old = float(saved[(name, band, method)][f"{split}_iou"])
                        largest = max(largest, abs(s[k]["iou"] - old))
    write_csv("fixed_threshold.csv", rows)

    for split in SPLITS:
        print(f"\n=== {split}: change in IoU, and precision / recall ===")
        print(f"{'band':4s} {'method':6s} {'filter':11s} {'thr move':>8s} {'image':>7s} {'thresh.':>7s} {'total':>7s}"
              f"   {'A prec/rec':>11s} {'B prec/rec':>11s} {'D prec/rec':>11s}")
        for r in rows:
            if r["split"] == split:
                pr = [f"{r[k + '_precision']:.3f}/{r[k + '_recall']:.3f}" for k in "ABD"]
                print(f"{r['band']:4s} {r['method']:6s} {r['condition']:11s} {r['thr_filter'] - r['thr_none']:+8.2f}"
                      f" {r['image_effect']:+7.3f} {r['threshold_effect']:+7.3f} {r['total_effect']:+7.3f}"
                      f"   {pr[0]} {pr[1]} {pr[2]}")
    print(f"\nCheck: largest IoU difference with results/threshold.csv = {largest:.4f} (should be below 0.002)")
    print("Saved results/analysis/fixed_threshold.csv")


if __name__ == "__main__":
    main()