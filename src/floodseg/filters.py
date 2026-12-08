"""Speckle filters for Sentinel-1 chips.

apply_filter() takes a chip in dB, shape (2, H, W) for VV and VH, and returns the
filtered chip in dB with the same shape. Missing pixels (NaN) stay missing.

Domains:
  - Lee, median and Gaussian work on linear intensity, where speckle is multiplicative.
    (The median gives the same result in dB or linear, because dB is monotonic.)
  - Bilateral works in dB, where its range parameter has a clear unit (dB).
"""

import cv2
import numpy as np
from scipy import ndimage

ENL = 4.4  # equivalent number of looks of Sentinel-1 IW GRD (ESA product specification)


def db_to_linear(db):
    return 10.0 ** (db / 10.0)


def linear_to_db(linear):
    return 10.0 * np.log10(np.maximum(linear, 1e-10))


def lee(band, size=5, enl=ENL):
    """Lee filter on one band in linear intensity.

    Speckle model: observed I = R * n, where n has mean 1 and variance 1/ENL.
    Output = local mean + w * (I - local mean), with
    w = estimated variance of R / local variance of I.
      flat area      -> w close to 0 -> output = local mean (strong smoothing)
      edge or target -> w close to 1 -> output = original pixel (kept)
    """
    mean = ndimage.uniform_filter(band, size)
    mean_sq = ndimage.uniform_filter(band**2, size)
    var = np.maximum(mean_sq - mean**2, 0.0)
    cu2 = 1.0 / enl  # squared coefficient of variation of the speckle
    var_r = np.maximum((var - mean**2 * cu2) / (1.0 + cu2), 0.0)
    w = var_r / np.maximum(var, 1e-12)
    return mean + w * (band - mean)


def median(band, size=5):
    return ndimage.median_filter(band, size=size)


def gaussian(band, size=5):
    """Gaussian whose kernel is exactly size x size (sigma = (size - 1) / 4)."""
    return ndimage.gaussian_filter(band, sigma=(size - 1) / 4, truncate=2.0)


def bilateral(band_db, size=5, sigma_db=3.0):
    """Bilateral filter in dB: averages neighbours only if their value is within ~sigma_db.

    Speckle varies by about 2 dB around the mean, so it is smoothed; a land-water
    edge is a jump of about 10 dB, so it is kept.
    """
    return cv2.bilateralFilter(band_db.astype(np.float32), d=size,
                               sigmaColor=sigma_db, sigmaSpace=(size - 1) / 4)

# Experimental conditions: name -> (filter, window size)
CONDITIONS = {
    "none": ("none", None),
    "lee5": ("lee", 5),
    "median5": ("median", 5),
    "gaussian5": ("gaussian", 5),
    "bilateral5": ("bilateral", 5),
    "lee3": ("lee", 3),
    "lee7": ("lee", 7),
}

FILTERS = {"lee": lee, "median": median, "gaussian": gaussian, "bilateral": bilateral}
DOMAIN = {"lee": "linear", "median": "linear", "gaussian": "linear", "bilateral": "db"}


def apply_filter(image_db, name, size=5):
    """Filter a (bands, H, W) dB image with one filter: 'none', 'lee', 'median', 'gaussian', 'bilateral'."""
    if name == "none":
        return image_db.copy()
    out = np.empty_like(image_db, dtype=np.float32)
    for b in range(image_db.shape[0]):
        band = image_db[b].astype(np.float64)
        missing = ~np.isfinite(band)
        if missing.all():
            out[b] = band
            continue
        # Fill missing pixels first, otherwise NaN spreads to every window that touches it
        band[missing] = np.median(band[~missing])
        if DOMAIN[name] == "linear":
            filtered = linear_to_db(FILTERS[name](db_to_linear(band), size))
        else:
            filtered = FILTERS[name](band, size)
        filtered[missing] = np.nan
        out[b] = filtered
    return out