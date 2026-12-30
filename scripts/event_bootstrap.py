"""Event-level confidence intervals for the U-Net filter comparisons.

scripts/analyze.py resamples single chips. Chips from the same flood share terrain, season
and acquisition conditions, so they are not independent. Here whole flood events are drawn
with replacement instead (10 events in the test split). Seeds are resampled as before.
Bolivia is a single event, so only chip-level intervals are possible there.

Multiple testing: 6 filters x 3 regions x 2 splits = 36 comparisons with 'none'.
p-values are two-sided bootstrap p-values, corrected with Holm's method over all 36.

Usage (from the project root):
    python scripts/event_bootstrap.py
Output: results/analysis/event_bootstrap.csv and a table in the terminal.
"""

import numpy as np

from analyze import REGIONS, SPLITS, ci, iou, load_unet_counts, write_csv
from floodseg.data import read_split
from floodseg.filters import CONDITIONS

N_BOOT = 20000
rng = np.random.default_rng(0)


def draw_weights(groups):
    """How many times each chip is used in each resample: (N_BOOT, chips).

    groups gives one label per chip. Whole groups are drawn with replacement, so passing
    event names resamples events, and passing chip ids resamples single chips.
    """
    names, index = np.unique(groups, return_inverse=True)
    n = len(names)
    draws = rng.multinomial(n, np.full(n, 1 / n), size=N_BOOT)
    return draws[:, index]


def resampled_iou(counts, weights):
    """Mean-over-seeds pooled IoU in each resample, for counts (seeds, chips, 4)."""
    n_seeds = counts.shape[0]
    pooled = np.einsum("bn,snk->bsk", weights, counts)
    per_seed = iou(pooled)
    seeds = rng.integers(n_seeds, size=(N_BOOT, n_seeds))
    return np.take_along_axis(per_seed, seeds, axis=1).mean(axis=1)


def p_value(diff):
    """Two-sided bootstrap p-value: how often the difference falls on the other side of 0."""
    tail = min((diff <= 0).sum(), (diff >= 0).sum())
    return min(1.0, 2 * (tail + 1) / (len(diff) + 1))


def holm(p):
    """Holm-adjusted p-values: smallest p times m, the next times m - 1, and so on."""
    p = np.asarray(p)
    order = np.argsort(p)
    stepped = p[order] * (len(p) - np.arange(len(p)))
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(stepped))
    return adjusted


def main():
    unet = load_unet_counts()
    filters = [c for c in CONDITIONS if c in unet and c != "none"]
    rows, p_values = [], []
    for split in SPLITS:
        chips = read_split(split)
        events = [c.rsplit("_", 1)[0] for c in chips]
        n_events = len(set(events))
        level = "event" if n_events > 1 else "chip"
        chip_weights = draw_weights(chips)
        main_weights = draw_weights(events) if level == "event" else chip_weights
        for region in REGIONS:
            none = unet["none"][(split, region)]
            none_chip = resampled_iou(none, chip_weights)
            none_main = resampled_iou(none, main_weights)
            for c in filters:
                counts = unet[c][(split, region)]
                point = iou(counts.sum(axis=1)).mean() - iou(none.sum(axis=1)).mean()
                clo, chi = ci(resampled_iou(counts, chip_weights) - none_chip)
                diff = resampled_iou(counts, main_weights) - none_main
                lo, hi = ci(diff)
                p_values.append(p_value(diff))
                rows.append({"split": split, "region": region, "condition": c,
                             "n_events": n_events, "level": level, "diff": round(point, 4),
                             "chip_low": round(clo, 4), "chip_high": round(chi, 4),
                             "low": round(lo, 4), "high": round(hi, 4)})
    for r, p, adjusted in zip(rows, p_values, holm(p_values)):
        r["p"], r["p_holm"] = round(p, 4), round(float(adjusted), 4)
    write_csv("event_bootstrap.csv", rows)

    print(f"{'split':8s} {'region':9s} {'filter':11s} {'diff':>7s}  {'chip-level CI':>18s}"
          f"  {'main CI':>18s} {'level':>6s} {'p':>7s} {'p_holm':>7s}")
    for r in rows:
        mark = " **" if r["p_holm"] < 0.05 else " *" if r["p"] < 0.05 else ""
        print(f"{r['split']:8s} {r['region']:9s} {r['condition']:11s} {r['diff']:+7.3f}"
              f"  [{r['chip_low']:+.4f}, {r['chip_high']:+.4f}]  [{r['low']:+.4f}, {r['high']:+.4f}]"
              f" {r['level']:>6s} {r['p']:7.4f} {r['p_holm']:7.4f}{mark}")
    print("*  = p < 0.05 before correction    ** = p < 0.05 after Holm correction (36 tests)")


if __name__ == "__main__":
    main()