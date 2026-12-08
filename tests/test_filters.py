"""Tests for the speckle filters on synthetic images (no dataset needed)."""

import numpy as np
import pytest

from floodseg.filters import ENL, apply_filter, db_to_linear, linear_to_db

NAMES = ["lee", "median", "gaussian", "bilateral"]


def speckled_image(seed=0, size=128):
    """A flat surface at -10 dB with simulated Sentinel-1 speckle (gamma noise, mean 1, ENL 4.4)."""
    rng = np.random.default_rng(seed)
    noise = rng.gamma(shape=ENL, scale=1 / ENL, size=(2, size, size))
    return linear_to_db(db_to_linear(-10.0) * noise).astype(np.float32)


def enl(image_db):
    """Equivalent number of looks = mean^2 / variance of linear intensity (higher = less speckle)."""
    x = db_to_linear(image_db.astype(np.float64))
    return x.mean() ** 2 / x.var()


def test_db_linear_round_trip():
    db = np.array([-30.0, -10.0, 0.0, 5.0])
    assert np.allclose(linear_to_db(db_to_linear(db)), db)


@pytest.mark.parametrize("name", NAMES + ["none"])
def test_shape_dtype_and_missing_pixels(name):
    image = speckled_image()
    image[:, :10, :10] = np.nan
    out = apply_filter(image, name)
    assert out.shape == image.shape and out.dtype == np.float32
    assert np.isnan(out[:, :10, :10]).all()       # missing stays missing
    assert np.isfinite(out[:, 10:, :]).all()      # NaN did not spread


@pytest.mark.parametrize("name", NAMES)
def test_constant_image_unchanged(name):
    image = np.full((2, 32, 32), -12.0, dtype=np.float32)
    assert np.allclose(apply_filter(image, name), image, atol=1e-4)


@pytest.mark.parametrize("name", NAMES)
def test_filters_reduce_speckle(name):
    image = speckled_image()
    assert 3.5 < enl(image) < 5.5                  # simulation matches ENL 4.4
    assert enl(apply_filter(image, name)) > enl(image) * 1.5