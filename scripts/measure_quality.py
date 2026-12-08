"""Measure speckle level, land/water separability and edge contrast for every condition.

Usage (from the project root):
    python scripts/measure_quality.py

Output: results/quality.csv and a table in the terminal.
Uses all chips except Bolivia (Bolivia stays untouched for the final cross-event test).
"""

import csv

import numpy as np
import rasterio

from floodseg.data import BANDS, LABEL_DIR, read_split, s1_dir_for
from floodseg.filters import CONDITIONS
from floodseg.quality import chip_measures, regions

MEASURES = ["enl_water", "separability", "edge_contrast"]
chips = [c for split in ["train", "valid", "test"] for c in read_split(split)]

# Masks depend only on the label and on missing pixels, so compute them once per chip
masks = {}
for chip_id in chips:
    with rasterio.open(LABEL_DIR / f"{chip_id}_LabelHand.tif") as src:
        label = src.read(1)
    with rasterio.open(s1_dir_for("none") / f"{chip_id}_S1Hand.tif") as src:
        missing = ~np.isfinite(src.read()).all(axis=0)
    masks[chip_id] = regions(label, missing)

rows = []
for condition in CONDITIONS:
    values = {(band, m): [] for band in BANDS for m in MEASURES}
    for chip_id in chips:
        with rasterio.open(s1_dir_for(condition) / f"{chip_id}_S1Hand.tif") as src:
            image = src.read()
        for b, band in enumerate(BANDS):
            for m, v in chip_measures(image[b], masks[chip_id]).items():
                if v is not None:
                    values[(band, m)].append(v)
    for band in BANDS:
        row = {"condition": condition, "band": band}
        for m in MEASURES:
            v = values[(band, m)]
            row[m] = float(np.median(v)) if v else float("nan")  # median over chips: robust to odd chips
            row[f"n_{m}"] = len(v)
        rows.append(row)

# Edge contrast relative to the unfiltered data: 100% = edges fully kept
for row in rows:
    ref = next(r for r in rows if r["condition"] == "none" and r["band"] == row["band"])
    row["edge_kept_pct"] = 100 * row["edge_contrast"] / ref["edge_contrast"]

with open("results/quality.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

print(f"Chips used: {len(chips)} | chips per measure (VV): "
      + ", ".join(f"{m} {rows[0]['n_' + m]}" for m in MEASURES))
print(f"\n{'condition':11s} {'band':4s} {'ENL water':>9s} {'separab.':>9s} {'edge dB':>8s} {'edge kept':>9s}")
for r in rows:
    print(f"{r['condition']:11s} {r['band']:4s} {r['enl_water']:9.2f} {r['separability']:9.2f}"
          f" {r['edge_contrast']:8.2f} {r['edge_kept_pct']:8.1f}%")
print("\nSaved results/quality.csv")