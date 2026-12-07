"""Load Sen1Floods11 hand-labeled chips for flood segmentation.

Rules (decided from scripts/check_data.py):
  1. Pixels with missing radar values (NaN) get label -1 and are ignored.
  2. Values are clipped to the 0.1% and 99.9% percentiles of the training split.
  3. Each band is standardised with the training mean and std.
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
STATS_PATH = PROJECT_ROOT / "results/train_band_stats.json"

IGNORE_INDEX = -1
BANDS = ["VV", "VH"]


def read_split(name):
    """Return the chip IDs (e.g. 'Ghana_103272') of an official split."""
    with open(SPLITS_DIR / f"flood_{name}_data.csv") as f:
        return [row[0].replace("_S1Hand.tif", "") for row in csv.reader(f) if row]


def load_band_stats(path=STATS_PATH):
    """Clip limits, mean and std per band, shaped (2, 1, 1) to apply to a (2, H, W) image."""
    with open(path) as f:
        stats = json.load(f)

    def per_band(key):
        return np.array([stats[b][key] for b in BANDS], dtype=np.float32).reshape(2, 1, 1)

    return per_band("p0.1"), per_band("p99.9"), per_band("mean"), per_band("std")


class Sen1Floods11(Dataset):
    """One item = {'image': (2, 512, 512) float tensor, 'label': (512, 512) long tensor, 'chip_id': str}."""

    def __init__(self, split, s1_dir=S1_DIR, augment=False):
        self.chip_ids = read_split(split)
        self.s1_dir = Path(s1_dir)  # later: a folder of filtered chips
        self.augment = augment
        self.low, self.high, self.mean, self.std = load_band_stats()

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

        if self.augment:
            image, label = self._augment(image, label)

        return {
            "image": torch.from_numpy(image.copy()),
            "label": torch.from_numpy(label.copy()),
            "chip_id": chip_id,
        }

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