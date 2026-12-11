"""Helpers for the live demo app (app.py, run with: streamlit run app.py).

Everything is computed live from the raw chip: the chosen filter is applied, the chip is
normalised with that condition's training statistics, then the U-Net trained on that
condition and Otsu (threshold fitted on that condition's training data) predict.
"""

import csv
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch
from matplotlib.colors import ListedColormap

from floodseg.data import IGNORE_INDEX, LABEL_DIR, PROJECT_ROOT, S1_DIR, STATS_DIR, load_band_stats
from floodseg.filters import CONDITIONS, apply_filter
from floodseg.metrics import confusion, scores
from floodseg.model import UNet

MASK_CMAP = ListedColormap(["#d9d9d9", "#ffffff", "#257de0"])  # -1 no data, 0 land, 1 water


def load_chip(chip_id=None, path=None):
    """A Sen1Floods11 chip by id (with its label), or any 2-band VV/VH GeoTIFF in dB (label None)."""
    path = Path(path) if path else S1_DIR / f"{chip_id}_S1Hand.tif"
    with rasterio.open(path) as src:
        image = src.read().astype(np.float32)
    label = None
    if chip_id and (LABEL_DIR / f"{chip_id}_LabelHand.tif").exists():
        with rasterio.open(LABEL_DIR / f"{chip_id}_LabelHand.tif") as src:
            label = src.read(1).astype(np.int64)
    # the U-Net needs height and width divisible by 16: crop the bottom/right edge if needed
    h, w = image.shape[1] // 16 * 16, image.shape[2] // 16 * 16
    image = image[:, :h, :w]
    if label is not None:
        label = label[:h, :w]
    return image, label


@lru_cache(maxsize=None)
def load_model(condition, seed=0):
    model = UNet()
    weights = PROJECT_ROOT / "results/runs" / f"{condition}_seed{seed}" / "best.pt"
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    return model.eval()


@lru_cache(maxsize=None)
def otsu_threshold_vh(condition):
    with open(PROJECT_ROOT / "results/threshold.csv") as f:
        return next(float(r["threshold_db"]) for r in csv.DictReader(f)
                    if r["condition"] == condition and r["band"] == "VH" and r["method"] == "otsu")


def unet_predict(image_db, condition, seed=0):
    """Same preprocessing as the training loader, then the U-Net's water mask (True = water)."""
    low, high, mean, std = load_band_stats(STATS_DIR / f"{condition}.json")
    missing = ~np.isfinite(image_db).all(axis=0)
    x = (np.clip(image_db, low, high) - mean) / std
    x[:, missing] = 0.0
    with torch.no_grad():
        logits = load_model(condition, seed)(torch.from_numpy(x[None].astype(np.float32)))
    return logits.argmax(dim=1)[0].numpy() == 1


def run(chip_id=None, path=None, condition="none", seed=0):
    """Filter, predict with U-Net and Otsu; return the figure and the scores (empty without a label)."""
    name, size = CONDITIONS[condition]
    raw, label = load_chip(chip_id, path)
    filtered = apply_filter(raw, name, size)
    missing = ~np.isfinite(raw).all(axis=0)
    preds = {"U-Net": unet_predict(filtered, condition, seed),
             "Otsu VH": filtered[1] < otsu_threshold_vh(condition)}

    results = {}
    if label is not None:
        label = np.where(missing, IGNORE_INDEX, label)
        results = {m: scores(confusion(p, label)) for m, p in preds.items()}

    panels = [("VV raw (dB)", raw[0], "gray"), (f"VV {condition}", filtered[0], "gray")]
    if label is not None:
        panels.append(("Label", label, MASK_CMAP))
    for m, p in preds.items():
        title = f"{m}" + (f"  IoU {results[m]['iou']:.2f}" if results else "")
        panels.append((title, np.where(missing, -1, p.astype(int)), MASK_CMAP))

    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.5))
    for ax, (title, img, cmap) in zip(axes, panels):
        if cmap == "gray":
            ax.imshow(img, cmap="gray", vmin=-25, vmax=0)
        else:
            ax.imshow(img, cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle(chip_id or Path(path).name, x=0.01, ha="left")
    fig.tight_layout()
    return fig, results


def filter_playground(chip_id, filter_name="lee", size=5, zoom=(slice(192, 320), slice(192, 320))):
    """Any filter at any odd window size (no model needed): full chip and a zoom; returns the figure."""
    raw, _ = load_chip(chip_id)
    filtered = apply_filter(raw, filter_name, size) if filter_name != "none" else raw
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5))
    for ax, (title, img) in zip(axes, [("raw", raw[0]), (f"{filter_name} {size}x{size}", filtered[0]),
                                       ("raw, zoom", raw[0][zoom]), ("filtered, zoom", filtered[0][zoom])]):
        ax.imshow(img, cmap="gray", vmin=-25, vmax=0)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    return fig