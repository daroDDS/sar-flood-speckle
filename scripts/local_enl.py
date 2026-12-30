"""Speckle level measured in small water windows.

scripts/measure_quality.py computes one ENL over all the inner water of a chip. That mixes
speckle with real brightness differences between water areas (wind, depth, separate lakes),
so the value is far too low (about 1.3, against 4.4 expected for Sentinel-1 IW GRD).

Here each chip is cut into small square windows. Only windows made entirely of inner water
(at least 5 pixels from any other class, no missing pixel) are used. Inside a small window
the true brightness is nearly constant, so the ENL reflects speckle much better.
  ENL of a chip      = median over its windows
  ENL of a condition = median over chips
The same windows are used for every condition, and none is picked for looking smooth, because
that would push the ENL up. Several window sizes are reported to check the choice of size.

Usage (from the project root):
    python scripts/local_enl.py
Output: results/analysis/local_enl.csv and tables in the terminal.
Uses all chips except Bolivia, like scripts/measure_quality.py.
"""

import csv
from pathlib import Path

import numpy as np
import rasterio
from scipy.stats import spearmanr

from floodseg.data import BANDS, LABEL_DIR, read_split, s1_dir_for
from floodseg.filters import CONDITIONS, db_to_linear
from floodseg.quality import regions

SIZES = [9, 15, 25]
MAIN_SIZE = 15


def windows(array, size):
    """Cut a 2-D array into non-overlapping size x size windows: (n_windows, size * size)."""
    h, w = (s // size for s in array.shape)
    tiles = array[:h * size, :w * size].reshape(h, size, w, size)
    return tiles.swapaxes(1, 2).reshape(h * w, size * size)


def chip_enl(band_db, water_inner, size):
    """Median ENL over the all-water windows of one band, and the number of windows."""
    chosen = windows(water_inner, size).all(axis=1)
    if not chosen.any():
        return None, 0
    values = db_to_linear(windows(band_db, size)[chosen].astype(np.float64))
    enl = values.mean(axis=1) ** 2 / np.maximum(values.var(axis=1, ddof=1), 1e-30)
    return float(np.median(enl)), int(chosen.sum())


def main():
    chips = [c for split in ["train", "valid", "test"] for c in read_split(split)]
    masks = {}
    for chip_id in chips:
        with rasterio.open(LABEL_DIR / f"{chip_id}_LabelHand.tif") as src:
            label = src.read(1)
        with rasterio.open(s1_dir_for("none") / f"{chip_id}_S1Hand.tif") as src:
            missing = ~np.isfinite(src.read()).all(axis=0)
        masks[chip_id] = regions(label, missing)["water_inner"]

    rows = []
    for condition in CONDITIONS:
        values = {(band, size): [] for band in BANDS for size in SIZES}
        n_windows = {size: 0 for size in SIZES}
        for chip_id in chips:
            with rasterio.open(s1_dir_for(condition) / f"{chip_id}_S1Hand.tif") as src:
                image = src.read()
            for size in SIZES:
                for b, band in enumerate(BANDS):
                    enl, n = chip_enl(image[b], masks[chip_id], size)
                    if enl is not None:
                        values[(band, size)].append(enl)
                n_windows[size] += n
        for band in BANDS:
            for size in SIZES:
                v = values[(band, size)]
                rows.append({"condition": condition, "band": band, "window": size,
                             "n_chips": len(v), "n_windows": n_windows[size],
                             "enl": round(float(np.median(v)), 3),
                             "enl_q25": round(float(np.percentile(v, 25)), 3),
                             "enl_q75": round(float(np.percentile(v, 75)), 3)})
    for r in rows:
        ref = next(x for x in rows if x["condition"] == "none"
                   and (x["band"], x["window"]) == (r["band"], r["window"]))
        r["gain"] = round(r["enl"] / ref["enl"], 2)

    out = Path("results/analysis/local_enl.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def get(condition, band, size):
        return next(r for r in rows if (r["condition"], r["band"], r["window"]) == (condition, band, size))

    for size in SIZES:
        first = get("none", "VV", size)
        print(f"window {size:2d} x {size:<2d}: {first['n_chips']} chips, {first['n_windows']} windows")
    print("\nENL of water (x gain against 'none')")
    print(f"{'condition':11s} {'band':4s}" + "".join(f"{f'{s} x {s}':>17s}" for s in SIZES))
    for band in BANDS:
        for condition in CONDITIONS:
            cells = [get(condition, band, s) for s in SIZES]
            print(f"{condition:11s} {band:4s}" + "".join(f"{r['enl']:9.2f} (x{r['gain']:5.2f})" for r in cells))

    # Does more speckle reduction go with a larger threshold gain? Only 6 filters: descriptive.
    thresholds = list(csv.DictReader(open("results/threshold.csv")))
    filters = [c for c in CONDITIONS if c != "none"]
    print(f"\nRank correlation over the 6 filters: ENL ({MAIN_SIZE} x {MAIN_SIZE}) against test IoU")
    for band in BANDS:
        for method in ["otsu", "best"]:
            iou = [next(float(t["test_iou"]) for t in thresholds
                        if (t["condition"], t["band"], t["method"]) == (c, band, method)) for c in filters]
            rho = spearmanr([get(c, band, MAIN_SIZE)["enl"] for c in filters], iou).statistic
            print(f"{band} {method:5s} rho = {rho:+.2f}")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()