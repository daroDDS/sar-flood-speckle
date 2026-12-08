"""Show one chip under every speckle filter, with a zoom to see edges and texture.

Usage (from the project root):
    python scripts/compare_filters.py Ghana_103272
    python scripts/compare_filters.py Ghana_103272 7      # window size 7 instead of 5
"""

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio

from floodseg.data import LABEL_DIR, S1_DIR
from floodseg.filters import apply_filter

NAMES = ["none", "lee", "median", "gaussian", "bilateral"]

chip_id = sys.argv[1] if len(sys.argv) > 1 else "Ghana_103272"
size = int(sys.argv[2]) if len(sys.argv) > 2 else 5

with rasterio.open(S1_DIR / f"{chip_id}_S1Hand.tif") as src:
    image = src.read().astype(np.float32)
with rasterio.open(LABEL_DIR / f"{chip_id}_LabelHand.tif") as src:
    label = src.read(1)

# Zoom: a 128 x 128 window centred on the first water pixel (or the chip centre)
water = np.argwhere(label == 1)
cy, cx = water[len(water) // 2] if len(water) else (256, 256)
y0, x0 = np.clip(cy - 64, 0, 384), np.clip(cx - 64, 0, 384)
zoom = (slice(y0, y0 + 128), slice(x0, x0 + 128))

fig, axes = plt.subplots(2, len(NAMES) + 1, figsize=(3 * (len(NAMES) + 1), 6.5))
for col, name in enumerate(NAMES):
    start = time.perf_counter()
    filtered = apply_filter(image, name, size)
    seconds = time.perf_counter() - start
    print(f"{name:9s} {seconds:6.2f} s")
    axes[0, col].imshow(filtered[0], cmap="gray", vmin=-25, vmax=0)
    axes[0, col].set_title(f"{name} ({size}x{size})" if name != "none" else "unfiltered")
    axes[1, col].imshow(filtered[0][zoom], cmap="gray", vmin=-25, vmax=0)
axes[0, -1].imshow(label, cmap="viridis", vmin=-1, vmax=1)
axes[0, -1].set_title("label")
axes[1, -1].imshow(label[zoom], cmap="viridis", vmin=-1, vmax=1)
axes[0, 0].set_ylabel("VV, full chip")
axes[1, 0].set_ylabel("VV, zoom 128 x 128")
for ax in axes.flat:
    ax.set_xticks([])
    ax.set_yticks([])
fig.suptitle(chip_id)
fig.tight_layout()

out = Path("results/figures") / f"filters_{chip_id}_{size}.png"
fig.savefig(out, dpi=110)
print(f"Saved {out}")