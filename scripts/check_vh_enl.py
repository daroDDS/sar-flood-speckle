"""Why is the ENL of unfiltered water lower in VH than in VV?

Idea to test: calm water is so dark in VH that the signal is close to the sensor's own noise.
When the average noise level is subtracted during preprocessing, the mean drops but the random
variation stays, so ENL = mean^2 / variance falls. If this is right, the ENL should be low in
the darkest windows and rise towards about 4.4 in brighter ones.

Uses the same 15 x 15 all-water windows as scripts/local_enl.py, unfiltered images only.

Usage (from the project root):
    python scripts/check_vh_enl.py
Output: results/analysis/enl_by_brightness.csv and a table in the terminal.
"""

import csv

import numpy as np
import rasterio
from scipy.stats import spearmanr

from floodseg.data import BANDS, LABEL_DIR, read_split, s1_dir_for
from floodseg.filters import db_to_linear, linear_to_db
from floodseg.quality import regions
from local_enl import MAIN_SIZE, windows

EDGES = [-np.inf, -30, -28, -26, -24, -22, -20, -18, -16, -14, np.inf]  # dB
MIN_WINDOWS = 30


def main():
    brightness = {band: [] for band in BANDS}
    enl = {band: [] for band in BANDS}
    for chip_id in [c for split in ["train", "valid", "test"] for c in read_split(split)]:
        with rasterio.open(LABEL_DIR / f"{chip_id}_LabelHand.tif") as src:
            label = src.read(1)
        with rasterio.open(s1_dir_for("none") / f"{chip_id}_S1Hand.tif") as src:
            image = src.read()
        inner = regions(label, ~np.isfinite(image).all(axis=0))["water_inner"]
        chosen = windows(inner, MAIN_SIZE).all(axis=1)
        if not chosen.any():
            continue
        for b, band in enumerate(BANDS):
            values = db_to_linear(windows(image[b], MAIN_SIZE)[chosen].astype(np.float64))
            mean = values.mean(axis=1)
            brightness[band].extend(linear_to_db(mean))
            enl[band].extend(mean**2 / np.maximum(values.var(axis=1, ddof=1), 1e-30))

    rows = []
    for band in BANDS:
        db, e = np.array(brightness[band]), np.array(enl[band])
        rho = spearmanr(db, e).statistic
        print(f"\n{band}: {len(db)} windows, median brightness {np.median(db):.1f} dB, "
              f"median ENL {np.median(e):.2f}, rank correlation brightness-ENL {rho:+.2f}")
        for lo, hi in zip(EDGES[:-1], EDGES[1:]):
            chosen = (db >= lo) & (db < hi)
            if chosen.sum() < MIN_WINDOWS:
                continue
            q25, q50, q75 = np.percentile(e[chosen], [25, 50, 75])
            rows.append({"band": band, "db_from": lo, "db_to": hi, "n_windows": int(chosen.sum()),
                         "enl": round(q50, 2), "enl_q25": round(q25, 2), "enl_q75": round(q75, 2)})
            print(f"  {lo:6.0f} to {hi:4.0f} dB  {chosen.sum():6d} windows   ENL {q50:5.2f}  (middle half {q25:.2f} to {q75:.2f})")

    with open("results/analysis/enl_by_brightness.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("\nSaved results/analysis/enl_by_brightness.csv")


if __name__ == "__main__":
    main()