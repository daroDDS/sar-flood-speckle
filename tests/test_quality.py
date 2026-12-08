"""Tests for the image-quality measures on synthetic images."""

import numpy as np

from floodseg.filters import ENL, apply_filter, db_to_linear, linear_to_db
from floodseg.quality import chip_measures, enl, regions


def scene(seed=0):
    """128 x 128: water (-20 dB) on the left half, land (-8 dB) on the right, with speckle."""
    rng = np.random.default_rng(seed)
    label = np.zeros((128, 128), dtype=np.int64)
    label[:, :64] = 1
    clean = np.where(label == 1, -20.0, -8.0)
    noise = rng.gamma(ENL, 1 / ENL, size=(2, 128, 128))
    image = linear_to_db(db_to_linear(clean) * noise).astype(np.float32)
    return image, label


def test_enl_of_simulated_speckle():
    rng = np.random.default_rng(1)
    assert abs(enl(rng.gamma(ENL, 1 / ENL, size=200_000)) - ENL) < 0.1


def test_regions():
    _, label = scene()
    masks = regions(label, np.zeros_like(label, dtype=bool), interior=5, edge_width=3)
    assert masks["water_edge"].sum() == 3 * 128      # 3 water columns next to land
    assert masks["land_edge"].sum() == 3 * 128       # 3 land columns next to water
    assert not (masks["water_inner"] & masks["water_edge"]).any()


def test_filter_raises_enl_and_separability_but_lowers_edge_contrast():
    image, label = scene()
    masks = regions(label, np.zeros_like(label, dtype=bool))
    before = chip_measures(image[0], masks)
    after = chip_measures(apply_filter(image, "gaussian", 7)[0], masks)
    assert 3.5 < before["enl_water"] < 5.5
    assert after["enl_water"] > before["enl_water"]
    assert after["separability"] > before["separability"]
    assert after["edge_contrast"] < before["edge_contrast"]