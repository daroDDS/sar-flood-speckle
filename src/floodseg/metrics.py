"""Segmentation metrics for the water class (label 1). Pixels labelled -1 are ignored.

Counts are summed over all chips of a split before computing the scores ("pooled").
A per-chip average would be undefined on chips without any water (IoU = 0 / 0).
"""

import numpy as np

IGNORE_INDEX = -1


def confusion(pred, label):
    """[TP, FP, FN, TN] for water, over valid pixels. pred: True/1 = water."""
    valid = label != IGNORE_INDEX
    p = np.asarray(pred)[valid].astype(bool)
    t = np.asarray(label)[valid] == 1
    return np.array([(p & t).sum(), (p & ~t).sum(), (~p & t).sum(), (~p & ~t).sum()], dtype=np.int64)


def scores(counts):
    """IoU, F1 (= Dice), precision, recall and accuracy from [TP, FP, FN, TN]."""
    tp, fp, fn, tn = (int(c) for c in counts)

    def ratio(a, b):
        return a / b if b else float("nan")

    return {
        "iou": ratio(tp, tp + fp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "accuracy": ratio(tp + tn, tp + fp + fn + tn),
    }