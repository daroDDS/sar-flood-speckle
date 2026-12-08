"""Image-quality measures: what does each filter do to the data, before any model is trained?

Three measures, computed per chip and per band, using the label to find regions:
  1. ENL of water interior : speckle level on calm water far from any edge
                             (higher = less speckle)
  2. Separability          : how far apart land and water values are, relative to their spread
                             (higher = easier to tell apart, e.g. with a threshold)
  3. Edge contrast         : land minus water, measured only in thin bands on each side of the
                             land-water boundary (drops when a filter blurs the edge)
"""

import numpy as np
from scipy import ndimage

from floodseg.filters import db_to_linear

MIN_PIXELS = 200  # ignore a region in a chip if it has fewer pixels than this


def enl(linear_values):
    """Equivalent number of looks = mean^2 / variance (on linear intensity)."""
    linear_values = np.asarray(linear_values, dtype=np.float64)
    return linear_values.mean() ** 2 / linear_values.var()


def regions(label, missing, interior=5, edge_width=3):
    """Boolean masks built from the label (pixels with missing radar values are excluded).

    water_inner : water at least `interior` pixels away from any non-water pixel
    water_edge  : water within `edge_width` pixels of land
    land_edge   : land within `edge_width` pixels of water
    """
    water = (label == 1) & ~missing
    land = (label == 0) & ~missing
    return {
        "water": water,
        "land": land,
        "water_inner": ndimage.binary_erosion(water, iterations=interior),
        "water_edge": water & ndimage.binary_dilation(land, iterations=edge_width),
        "land_edge": land & ndimage.binary_dilation(water, iterations=edge_width),
    }


def chip_measures(band_db, masks):
    """The three measures for one band of one chip; None where a region is too small."""
    out = {"enl_water": None, "separability": None, "edge_contrast": None}
    if masks["water_inner"].sum() >= MIN_PIXELS:
        out["enl_water"] = enl(db_to_linear(band_db[masks["water_inner"]]))
    if masks["water"].sum() >= MIN_PIXELS and masks["land"].sum() >= MIN_PIXELS:
        w, l = band_db[masks["water"]], band_db[masks["land"]]
        out["separability"] = (l.mean() - w.mean()) / np.sqrt((l.var() + w.var()) / 2)
    if masks["water_edge"].sum() >= MIN_PIXELS and masks["land_edge"].sum() >= MIN_PIXELS:
        out["edge_contrast"] = band_db[masks["land_edge"]].mean() - band_db[masks["water_edge"]].mean()
    return out