"""Write a filtered copy of every chip for each experimental condition,
then compute each condition's training statistics.

Output:
    data/processed/<condition>/<chip>_S1Hand.tif   (filtered chips, in dB)
    results/band_stats/<condition>.json            (mean, std, clip limits on the training split)

Usage (from the project root):
    python scripts/make_filtered.py                  # all conditions
    python scripts/make_filtered.py lee5 median5     # only some conditions

Existing files are skipped. If you change a filter, delete its folder in data/processed first.
"""

import json
import sys
import time

import numpy as np
import rasterio

from floodseg.data import S1_DIR, STATS_DIR, compute_band_stats, read_split, s1_dir_for
from floodseg.filters import CONDITIONS, apply_filter

conditions = sys.argv[1:] or list(CONDITIONS)
all_chips = [c for split in ["train", "valid", "test", "bolivia"] for c in read_split(split)]
STATS_DIR.mkdir(parents=True, exist_ok=True)

for condition in conditions:
    name, size = CONDITIONS[condition]
    out_dir = s1_dir_for(condition)
    start = time.perf_counter()

    if condition != "none":
        out_dir.mkdir(parents=True, exist_ok=True)
        for chip_id in all_chips:
            out_path = out_dir / f"{chip_id}_S1Hand.tif"
            if out_path.exists():
                continue
            with rasterio.open(S1_DIR / f"{chip_id}_S1Hand.tif") as src:
                image = src.read().astype(np.float32)
                profile = src.profile  # keeps size, bands and georeferencing
            filtered = apply_filter(image, name, size)
            profile.update(dtype="float32", compress="deflate", predictor=3)
            with rasterio.open(out_path, "w", **profile) as dst:
                dst.write(filtered)

    stats = compute_band_stats(read_split("train"), out_dir)
    with open(STATS_DIR / f"{condition}.json", "w") as f:
        json.dump(stats, f, indent=2)

    seconds = time.perf_counter() - start
    print(f"{condition:11s} {seconds:6.1f} s | VV mean {stats['VV']['mean']:6.2f} std {stats['VV']['std']:5.2f}"
          f" | VH mean {stats['VH']['mean']:6.2f} std {stats['VH']['std']:5.2f}")