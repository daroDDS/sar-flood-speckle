"""Check the whole Sen1Floods11 hand-labeled subset before writing the data loader.

"""

import csv
import json
from pathlib import Path

import numpy as np
import rasterio

ROOT = Path("data/sen1floods11/v1.1")
S1_DIR = ROOT / "data/flood_events/HandLabeled/S1Hand"
LABEL_DIR = ROOT / "data/flood_events/HandLabeled/LabelHand"
SPLITS_DIR = ROOT / "splits/flood_handlabeled"
SPLITS = ["train", "valid", "test", "bolivia"]


def read_split(name):
    """Return the chip IDs (e.g. 'Ghana_103272') listed in flood_<name>_data.csv."""
    with open(SPLITS_DIR / f"flood_{name}_data.csv") as f:
        return [row[0].replace("_S1Hand.tif", "") for row in csv.reader(f) if row]


def event(chip_id):
    """'Ghana_103272' -> 'Ghana'."""
    return chip_id.split("_")[0]


def read_chip(chip_id):
    """Return the radar image (2, 512, 512) in dB and the label (512, 512)."""
    with rasterio.open(S1_DIR / f"{chip_id}_S1Hand.tif") as src:
        s1 = src.read()
    with rasterio.open(LABEL_DIR / f"{chip_id}_LabelHand.tif") as src:
        label = src.read(1)
    return s1, label


splits = {name: read_split(name) for name in SPLITS}

# 1. Chips and flood events in each split
print("1. Chips and events per split")
for name, ids in splits.items():
    events = sorted(set(event(c) for c in ids))
    print(f"  {name:8s} {len(ids):3d} chips | events: {', '.join(events)}")

# 2. Is Bolivia really held out?
print("\n2. Overlap between splits")
all_ids = [c for ids in splits.values() for c in ids]
print(f"  chips listed in more than one split: {len(all_ids) - len(set(all_ids))}")
for name in ["train", "valid", "test"]:
    n = sum(event(c) == "Bolivia" for c in splits[name])
    print(f"  Bolivia chips in {name}: {n}")

# 3. Missing pixels and label content
print("\n3. Missing pixels and labels")
for name, ids in splits.items():
    chips_with_nan = 0
    nan_pixels = 0
    nan_pixels_labelled_nodata = 0
    chips_without_water = 0
    counts = np.zeros(3, dtype=np.int64)  # pixels with label -1, 0, 1
    for c in ids:
        s1, label = read_chip(c)
        nan_mask = ~np.isfinite(s1).all(axis=0)  # True where VV or VH is missing
        if nan_mask.any():
            chips_with_nan += 1
            nan_pixels += nan_mask.sum()
            nan_pixels_labelled_nodata += (label[nan_mask] == -1).sum()
        if not (label == 1).any():
            chips_without_water += 1
        counts += [(label == v).sum() for v in (-1, 0, 1)]
    share = counts / counts.sum()
    print(f"  {name:8s} no data {share[0]:5.1%} | land {share[1]:5.1%} | water {share[2]:5.1%}"
          f" | chips without water: {chips_without_water}")
    print(f"           chips with missing pixels: {chips_with_nan}, missing pixels: {nan_pixels}"
          f" (of which labelled -1: {nan_pixels_labelled_nodata})")

# 4. VV and VH value distribution on the training split
print("\n4. VV and VH values on the training split (dB)")
samples = {"VV": [], "VH": []}
for c in splits["train"]:
    s1, _ = read_chip(c)
    s1 = s1[:, ::4, ::4]  # every 4th pixel in each direction: enough for statistics, 16x less memory
    for b, band in enumerate(["VV", "VH"]):
        values = s1[b]
        samples[band].append(values[np.isfinite(values)])

stats = {}
for band, parts in samples.items():
    v = np.concatenate(parts)
    p = np.percentile(v, [0.1, 1, 50, 99, 99.9])
    stats[band] = {
        "mean": round(float(v.mean()), 3),
        "std": round(float(v.std()), 3),
        "p0.1": round(float(p[0]), 2), "p1": round(float(p[1]), 2), "median": round(float(p[2]), 2),
        "p99": round(float(p[3]), 2), "p99.9": round(float(p[4]), 2),
    }
    print(f"  {band}: mean {v.mean():6.2f}, std {v.std():5.2f} | 0.1% {p[0]:6.2f}, 1% {p[1]:6.2f},"
          f" median {p[2]:6.2f}, 99% {p[3]:6.2f}, 99.9% {p[4]:6.2f}")

Path("results").mkdir(exist_ok=True)
with open("results/train_band_stats.json", "w") as f:
    json.dump(stats, f, indent=2)
print("\nSaved results/train_band_stats.json")