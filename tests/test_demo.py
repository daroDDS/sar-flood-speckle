"""The demo must preprocess exactly like the training loader."""

import numpy as np
import pytest

from floodseg.data import STATS_DIR, Sen1Floods11, load_band_stats
from floodseg.demo import load_chip

pytestmark = pytest.mark.skipif(not (STATS_DIR / "none.json").exists(), reason="run make_filtered.py first")


def test_demo_input_matches_loader():
    item = Sen1Floods11("test", "none")[0]
    image, _ = load_chip(item["chip_id"])
    low, high, mean, std = load_band_stats(STATS_DIR / "none.json")
    missing = ~np.isfinite(image).all(axis=0)
    x = (np.clip(image, low, high) - mean) / std
    x[:, missing] = 0.0
    assert np.allclose(x, item["image"].numpy(), atol=1e-5)