"""Tests for metrics and thresholds."""

import numpy as np
import pytest

from floodseg.metrics import confusion, scores
from floodseg.threshold import best_threshold, otsu_threshold


def test_confusion_and_scores():
    label = np.array([1, 1, 0, 0, -1])
    pred = np.array([1, 0, 1, 0, 1])           # last pixel ignored
    counts = confusion(pred, label)
    assert counts.tolist() == [1, 1, 1, 1]     # TP, FP, FN, TN
    s = scores(counts)
    assert s["iou"] == pytest.approx(1 / 3)
    assert s["f1"] == pytest.approx(0.5)
    assert s["precision"] == 0.5 and s["recall"] == 0.5


def test_perfect_prediction():
    label = np.array([1, 0, 1, -1])
    s = scores(confusion(label == 1, label))
    assert s["iou"] == 1.0 and s["f1"] == 1.0


def test_otsu_on_two_equal_classes():
    rng = np.random.default_rng(0)
    values = np.concatenate([rng.normal(-20, 1.5, 50_000), rng.normal(-8, 1.5, 50_000)])
    assert otsu_threshold(values) == pytest.approx(-14, abs=0.5)


def test_best_threshold_separates_separable_classes():
    rng = np.random.default_rng(0)
    water = rng.uniform(-25, -18, 5_000)
    land = rng.uniform(-12, -5, 45_000)
    values = np.concatenate([water, land])
    is_water = np.arange(values.size) < water.size
    t = best_threshold(values, is_water)
    assert -18 <= t <= -12
    assert scores(confusion(values < t, is_water.astype(int)))["iou"] == 1.0