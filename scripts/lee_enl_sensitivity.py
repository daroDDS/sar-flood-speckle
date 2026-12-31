"""Does the Lee filter's assumed number of looks matter?

The Lee filter is told how much speckle to expect. We used ENL = 4.4 (product specification),
but unfiltered VH water measured only about 1.9 (scripts/local_enl.py). A lower value means
"expect more speckle", so the filter smooths more. Here the Lee filter is rerun with several
values, and both thresholds are refitted on the training split each time. The U-Net is not
retrained, so this checks the threshold results only.

Usage (from the project root):
    python scripts/lee_enl_sensitivity.py
Output: results/analysis/lee_enl_sensitivity.csv and a table in the terminal.
"""

import csv

import numpy as np
import rasterio

from analyze import SPLITS, write_csv
from evaluate import region_masks
from floodseg.data import BANDS, IGNORE_INDEX, LABEL_DIR, read_split, s1_dir_for
from floodseg.filters import ENL, db_to_linear, lee, linear_to_db
from floodseg.metrics import confusion, scores
from floodseg.threshold import best_threshold, otsu_threshold

LOOKS = [2.0, 3.0, ENL, 8.0]
SIZES = [5, 7]


def read_chip(chip_id):
    """Unfiltered dB image, and its label with missing radar pixels marked as no data."""
    with rasterio.open(s1_dir_for("none") / f"{chip_id}_S1Hand.tif") as src:
        image = src.read().astype(np.float32)
    with rasterio.open(LABEL_DIR / f"{chip_id}_LabelHand.tif") as src:
        label = src.read(1).astype(np.int64)
    label[~np.isfinite(image).all(axis=0)] = IGNORE_INDEX
    return image, label


def filtered(band_db, size, looks):
    """Lee filter with a chosen number of looks; same handling of missing pixels as apply_filter."""
    band = band_db.astype(np.float64)
    missing = ~np.isfinite(band)
    if missing.all():
        return band_db
    band[missing] = np.median(band[~missing])
    out = linear_to_db(lee(db_to_linear(band), size, looks)).astype(np.float32)
    out[missing] = np.nan
    return out


def main():
    settings = [(size, looks) for size in SIZES for looks in LOOKS]
    train = {(s, band): [] for s in settings for band in BANDS}
    train_labels = []
    for chip_id in read_split("train"):
        image, label = read_chip(chip_id)
        valid = label[::4, ::4] != IGNORE_INDEX
        train_labels.append(label[::4, ::4][valid])
        for s in settings:
            for b, band in enumerate(BANDS):
                train[(s, band)].append(filtered(image[b], *s)[::4, ::4][valid])
    water = np.concatenate(train_labels) == 1
    thresholds = {}
    for (s, band), parts in train.items():
        values = np.concatenate(parts)
        thresholds[(s, band)] = {"otsu": otsu_threshold(values), "best": best_threshold(values, water)}
    del train
    print("thresholds fitted")

    counts = {}
    for split in SPLITS:
        for chip_id in read_split(split):
            image, label = read_chip(chip_id)
            edge_label = np.where(region_masks(label)["edge"], label, IGNORE_INDEX)
            for s in settings:
                for b, band in enumerate(BANDS):
                    values = filtered(image[b], *s)
                    for method, t in thresholds[(s, band)].items():
                        for region, y in [("all", label), ("edge", edge_label)]:
                            key = (s, band, method, split, region)
                            counts[key] = counts.get(key, 0) + confusion(values < t, y)
        print(f"done: {split}")

    saved = {(r["condition"], r["band"], r["method"]): r for r in csv.DictReader(open("results/threshold.csv"))}
    rows, largest = [], 0.0
    for band in BANDS:
        for method in ["otsu", "best"]:
            for s in settings:
                row = {"band": band, "method": method, "window": s[0], "enl": s[1],
                       "threshold_db": round(thresholds[(s, band)][method], 2)}
                for split in SPLITS:
                    for region in ["all", "edge"]:
                        row[f"{split}_{region}"] = round(scores(counts[(s, band, method, split, region)])["iou"], 4)
                rows.append(row)
                if s[1] == ENL:
                    old = saved[(f"lee{s[0]}", band, method)]
                    largest = max(largest, *(abs(row[f"{x}_all"] - float(old[f"{x}_iou"])) for x in SPLITS))
    write_csv("lee_enl_sensitivity.csv", rows)

    print(f"\n{'band':4s} {'method':6s} {'window':>6s} {'ENL':>5s} {'thr dB':>7s} | {'test':>6s} {'edge':>6s} | {'Bolivia':>7s} {'edge':>6s}")
    for band in BANDS:
        for method in ["otsu", "best"]:
            none = saved[("none", band, method)]
            print(f"{band:4s} {method:6s} no filter    {float(none['threshold_db']):7.2f} | {float(none['test_iou']):6.3f}"
                  f" {'':6s} | {float(none['bolivia_iou']):7.3f}")
            for r in rows:
                if (r["band"], r["method"]) == (band, method):
                    print(f"{band:4s} {method:6s} {r['window']:6d} {r['enl']:5.1f} {r['threshold_db']:7.2f} |"
                          f" {r['test_all']:6.3f} {r['test_edge']:6.3f} | {r['bolivia_all']:7.3f} {r['bolivia_edge']:6.3f}")
    print(f"\nCheck: largest difference at ENL = {ENL} with results/threshold.csv = {largest:.4f} (should be below 0.002)")
    print("Saved results/analysis/lee_enl_sensitivity.csv")


if __name__ == "__main__":
    main()