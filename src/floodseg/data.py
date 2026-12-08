"""Load Sen1Floods11 hand-labeled chips for flood segmentation.

Rules (decided from scripts/check_data.py):
  1. Pixels with missing radar values (NaN) get label -1 and are ignored.
  2. Values are clipped to the 0.1% and 99.9% percentiles of the training split.
  3. Each band is standardised with the training mean and std.
    (2 and 3 use the statistics of the chosen condition, written by scripts/make_filtered.py)
  4. Missing pixels are then set to 0 (= the band mean).
All statistics come from the training split only (no information from the test sets).
"""

import csv
import json
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data/sen1floods11/v1.1"
S1_DIR = DATA_ROOT / "data/flood_events/HandLabeled/S1Hand"
LABEL_DIR = DATA_ROOT / "data/flood_events/HandLabeled/LabelHand"
SPLITS_DIR = DATA_ROOT / "splits/flood_handlabeled"
PROCESSED_DIR = PROJECT_ROOT / "data/processed"
STATS_DIR = PROJECT_ROOT / "results/band_stats"

IGNORE_INDEX = -1
BANDS = ["VV", "VH"]


def read_split(name):
    """Return the chip IDs (e.g. 'Ghana_103272') of an official split."""
    with open(SPLITS_DIR / f"flood_{name}_data.csv") as f:
        return [row[0].replace("_S1Hand.tif", "") for row in csv.reader(f) if row]


def s1_dir_for(condition):
    """Folder of the radar chips for a condition: original chips for 'none', filtered copies otherwise."""
    return S1_DIR if condition == "none" else PROCESSED_DIR / condition


def compute_band_stats(chip_ids, s1_dir):
    """Mean, std and 0.1% / 99.9% percentiles per band, from every 4th pixel of the given chips."""
    samples = {b: [] for b in BANDS}
    for chip_id in chip_ids:
        with rasterio.open(Path(s1_dir) / f"{chip_id}_S1Hand.tif") as src:
            image = src.read()[:, ::4, ::4]
        for i, band in enumerate(BANDS):
            values = image[i]
            samples[band].append(values[np.isfinite(values)])
    stats = {}
    for band, parts in samples.items():
        v = np.concatenate(parts).astype(np.float64)
        p01, p999 = np.percentile(v, [0.1, 99.9])
        stats[band] = {"mean": round(float(v.mean()), 3), "std": round(float(v.std()), 3),
                       "p0.1": round(float(p01), 2), "p99.9": round(float(p999), 2)}
    return stats


def load_band_stats(path):
    """Clip limits, mean and std per band, shaped (2, 1, 1) to apply to a (2, H, W) image."""
    with open(path) as f:
        stats = json.load(f)

    def per_band(key):
        return np.array([stats[b][key] for b in BANDS], dtype=np.float32).reshape(2, 1, 1)

    return per_band("p0.1"), per_band("p99.9"), per_band("mean"), per_band("std")


class Sen1Floods11(Dataset):
    """One item = {'image': (2, 512, 512) float tensor, 'label': (512, 512) long tensor, 'chip_id': str}."""

    def __init__(self, split, condition="none", augment=False, crop=None):
        self.chip_ids = read_split(split)
        self.condition = condition
        self.s1_dir = s1_dir_for(condition)
        self.augment = augment
        self.crop = crop  # e.g. 256: random crop of crop x crop pixels (training only)
        # statistics of THIS condition's training chips (filtering shifts the values)
        self.low, self.high, self.mean, self.std = load_band_stats(STATS_DIR / f"{condition}.json")

    def __len__(self):
        return len(self.chip_ids)

    def __getitem__(self, i):
        chip_id = self.chip_ids[i]
        with rasterio.open(self.s1_dir / f"{chip_id}_S1Hand.tif") as src:
            image = src.read().astype(np.float32)
        with rasterio.open(LABEL_DIR / f"{chip_id}_LabelHand.tif") as src:
            label = src.read(1).astype(np.int64)

        # 1. No radar value -> nothing to predict from: ignore the pixel
        missing = ~np.isfinite(image).all(axis=0)
        label[missing] = IGNORE_INDEX

        # 2. Clip extreme values, 3. standardise each band
        image = np.clip(image, self.low, self.high)
        image = (image - self.mean) / self.std

        # 4. Replace missing values by 0 (the band mean after standardising)
        image[:, missing] = 0.0

        if self.crop:
            image, label = self._random_crop(image, label, self.crop)
        if self.augment:
            image, label = self._augment(image, label)

        return {
            "image": torch.from_numpy(image.copy()),
            "label": torch.from_numpy(label.copy()),
            "chip_id": chip_id,
        }

    @staticmethod
    def _random_crop(image, label, size):
        """The same random size x size window from image and label."""
        height, width = label.shape
        y0 = int(torch.randint(0, height - size + 1, (1,)).item())
        x0 = int(torch.randint(0, width - size + 1, (1,)).item())
        return image[:, y0:y0 + size, x0:x0 + size], label[y0:y0 + size, x0:x0 + size]

    @staticmethod
    def _augment(image, label):
        """Random flips and 90-degree rotations, applied identically to image and label."""
        if torch.rand(1).item() < 0.5:
            image, label = image[:, :, ::-1], label[:, ::-1]  # left-right
        if torch.rand(1).item() < 0.5:
            image, label = image[:, ::-1, :], label[::-1, :]  # up-down
        k = int(torch.randint(0, 4, (1,)).item())
        image = np.rot90(image, k, axes=(1, 2))
        label = np.rot90(label, k, axes=(0, 1))
        return image, label