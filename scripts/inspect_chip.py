"""Print information about one Sen1Floods11 chip and save a figure of it.

"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio

DATA = Path("data/sen1floods11/v1.1/data/flood_events/HandLabeled")


def describe(name, array):
    """Print shape, type, missing values and value range of an array."""
    finite = array[np.isfinite(array)]
    print(f"{name}: shape {array.shape}, dtype {array.dtype}")
    print(f"  missing (NaN/inf) pixels: {array.size - finite.size}")
    print(f"  min {finite.min():.2f}, max {finite.max():.2f}, mean {finite.mean():.2f}")


chip_id = sys.argv[1] if len(sys.argv) > 1 else "Ghana_103272"

# 1. Radar image: 2 bands (VV, VH) in decibels
with rasterio.open(DATA / "S1Hand" / f"{chip_id}_S1Hand.tif") as src:
    s1 = src.read()                 # shape (bands, height, width)
    print(f"Bands: {src.count}, size: {src.width} x {src.height}, CRS: {src.crs}")
describe("VV", s1[0])
describe("VH", s1[1])

# 2. Label: -1 = no data, 0 = not water, 1 = water
with rasterio.open(DATA / "LabelHand" / f"{chip_id}_LabelHand.tif") as src:
    label = src.read(1)             # read(1) = first (and only) band
values, counts = np.unique(label, return_counts=True)
print(f"Label: dtype {label.dtype}")
for v, c in zip(values, counts):
    print(f"  value {v:2d}: {c:6d} pixels ({c / label.size:.1%})")

# 3. Figure: VV, VH and label side by side
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
axes[0].imshow(s1[0], cmap="gray", vmin=-25, vmax=0)
axes[0].set_title("VV (dB)")
axes[1].imshow(s1[1], cmap="gray", vmin=-30, vmax=-5)
axes[1].set_title("VH (dB)")
axes[2].imshow(label, cmap="viridis", vmin=-1, vmax=1)
axes[2].set_title("Label (-1 no data, 0 land, 1 water)")
for ax in axes:
    ax.axis("off")
fig.suptitle(chip_id)
fig.tight_layout()

out = Path("results/figures") / f"chip_{chip_id}.png"
fig.savefig(out, dpi=120)
print(f"Saved {out}")