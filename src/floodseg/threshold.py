"""Threshold segmentation: a pixel is water if its value (dB) is BELOW the threshold."""

import numpy as np


def otsu_threshold(values, bins=256):
    """Otsu's method: the threshold that maximises the between-class variance.

    For every candidate split of the histogram into a dark class (water) and a bright
    class (land): between-class variance = w_dark * w_bright * (mean_dark - mean_bright)^2.
    Unsupervised: it does not use the labels.
    """
    hist, edges = np.histogram(values, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    w_dark = np.cumsum(hist).astype(np.float64)
    w_bright = w_dark[-1] - w_dark
    sum_dark = np.cumsum(hist * centers)
    mean_dark = sum_dark / np.maximum(w_dark, 1)
    mean_bright = (sum_dark[-1] - sum_dark) / np.maximum(w_bright, 1)
    between = w_dark * w_bright * (mean_dark - mean_bright) ** 2
    k = int(np.argmax(between))
    return float(edges[k + 1])


def best_threshold(values, is_water, bins=512):
    """Supervised: the threshold with the highest water IoU on the given (training) pixels.

    The best single threshold for the TRAINING pixels. On other flood events it is no longer
    optimal, because water can look different there (cross-event shift).
    """
    edges = np.histogram_bin_edges(values, bins=bins)
    hist_water, _ = np.histogram(values[is_water], bins=edges)
    hist_land, _ = np.histogram(values[~is_water], bins=edges)
    tp = np.cumsum(hist_water)               # water below each candidate threshold
    fp = np.cumsum(hist_land)                # land below each candidate threshold
    fn = hist_water.sum() - tp
    iou = tp / np.maximum(tp + fp + fn, 1)
    k = int(np.argmax(iou))
    return float(edges[k + 1])