"""Final analysis from the per-chip counts written by scripts/evaluate.py.

1. U-Net IoU per condition with a 95% confidence interval, and the difference with
   'none' (is the filter really better or worse, or is it noise?)
2. Edge against interior: does filtering hurt pixels near water boundaries?
3. U-Net against threshold methods on test and Bolivia
4. Per-chip scores, to choose failure cases

Confidence intervals: bootstrap. 2000 times, draw the chips again with replacement (the
same chips for every method, so comparisons are paired) and the seeds again with
replacement, recompute the pooled IoU, and keep the 2.5% and 97.5% percentiles.
This covers two sources of uncertainty: which chips we happened to test on, and which
random seed trained the model.

Usage (from the project root):
    python scripts/analyze.py
Output: results/analysis/*.csv and tables in the terminal.
"""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from floodseg.data import read_split
from floodseg.filters import CONDITIONS

SPLITS = ["test", "bolivia"]
REGIONS = ["all", "edge", "interior"]
N_BOOT = 2000
OUT = Path("results/analysis")
rng = np.random.default_rng(0)


def iou(counts):
    """IoU from counts [..., 4] = TP, FP, FN, TN."""
    tp, fp, fn = counts[..., 0], counts[..., 1], counts[..., 2]
    return tp / np.maximum(tp + fp + fn, 1)


def load_unet_counts():
    """counts[condition][(split, region)] = array (seeds, chips, 4), chips in split order."""
    raw = defaultdict(dict)
    for path in sorted(Path("results/runs").glob("*_seed*/per_chip.csv")):
        condition, seed = path.parent.name.rsplit("_seed", 1)
        table = defaultdict(dict)
        for r in csv.DictReader(open(path)):
            table[(r["split"], r["region"])][r["chip_id"]] = [int(r[k]) for k in ("tp", "fp", "fn", "tn")]
        raw[condition][int(seed)] = table
    counts = {}
    for condition, seeds in raw.items():
        counts[condition] = {
            (split, region): np.array([[seeds[s][(split, region)][c] for c in read_split(split)]
                                       for s in sorted(seeds)])
            for split in SPLITS for region in REGIONS
        }
    return counts


def load_threshold_counts(band="VH"):
    """counts[(method, condition)][(split, region)] = array (1, chips, 4)."""
    table = defaultdict(lambda: defaultdict(dict))
    for r in csv.DictReader(open("results/threshold_per_chip.csv")):
        if r["band"] == band:
            table[(r["method"], r["condition"])][(r["split"], r["region"])][r["chip_id"]] = \
                [int(r[k]) for k in ("tp", "fp", "fn", "tn")]
    return {key: {sr: np.array([[chips[c] for c in read_split(sr[0])]]) for sr, chips in d.items()}
            for key, d in table.items()}


def bootstrap(arrays):
    """Bootstrap the mean-over-seeds pooled IoU of several (seeds, chips, 4) arrays at once.

    Returns (point estimates, samples of shape (N_BOOT, n_arrays)). Chips are resampled
    identically for all arrays (paired); seeds are resampled per array.
    """
    n_chips = arrays[0].shape[1]
    point = np.array([iou(a.sum(axis=1)).mean() for a in arrays])
    samples = np.empty((N_BOOT, len(arrays)))
    for b in range(N_BOOT):
        weights = np.bincount(rng.integers(n_chips, size=n_chips), minlength=n_chips)
        for j, a in enumerate(arrays):
            seeds = rng.integers(a.shape[0], size=a.shape[0])
            pooled = np.einsum("n,snk->sk", weights, a[seeds])
            samples[b, j] = iou(pooled).mean()
    return point, samples


def ci(x):
    return np.percentile(x, 2.5), np.percentile(x, 97.5)


def write_csv(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    unet = load_unet_counts()
    thresholds = load_threshold_counts("VH")
    conditions = [c for c in CONDITIONS if c in unet]

    # 1 + 2. U-Net per condition and region, with the paired difference to 'none'
    rows = []
    for split in SPLITS:
        for region in REGIONS:
            arrays = [unet[c][(split, region)] for c in conditions]
            point, samples = bootstrap(arrays)
            ref = conditions.index("none")
            for j, c in enumerate(conditions):
                diff = samples[:, j] - samples[:, ref]
                lo, hi = ci(samples[:, j])
                dlo, dhi = ci(diff)
                rows.append({"split": split, "region": region, "condition": c,
                             "n_seeds": arrays[j].shape[0], "iou": round(point[j], 4),
                             "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                             "diff_vs_none": round(point[j] - point[ref], 4),
                             "diff_ci_low": round(dlo, 4), "diff_ci_high": round(dhi, 4),
                             "p_better_than_none": round(float((diff > 0).mean()), 3)})
    write_csv("unet_conditions.csv", rows)

    for split in SPLITS:
        print(f"\n=== U-Net, {split}: IoU [95% CI] and difference with 'none' [95% CI] ===")
        print(f"{'condition':11s} {'region':8s} {'IoU':>6s} {'CI':>15s} {'diff':>7s} {'diff CI':>17s}")
        for r in rows:
            if r["split"] == split:
                sig = "  *" if r["diff_ci_low"] > 0 or r["diff_ci_high"] < 0 else ""
                print(f"{r['condition']:11s} {r['region']:8s} {r['iou']:6.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]"
                      f" {r['diff_vs_none']:+7.3f} [{r['diff_ci_low']:+.3f}, {r['diff_ci_high']:+.3f}]{sig}")
    print("(* = the 95% CI of the difference excludes 0)")

    # 3. U-Net against threshold methods (VH band), all regions
    methods = [("U-Net", c) for c in conditions] + sorted(thresholds)
    rows = []
    for split in SPLITS:
        arrays = [unet[c][(split, "all")] if m == "U-Net" else thresholds[(m, c)][(split, "all")]
                  for m, c in methods]
        point, samples = bootstrap(arrays)
        ref = methods.index(("U-Net", "none"))
        for j, (m, c) in enumerate(methods):
            lo, hi = ci(samples[:, j])
            dlo, dhi = ci(samples[:, j] - samples[:, ref])
            rows.append({"split": split, "method": m if m == "U-Net" else f"{m}_VH", "condition": c,
                         "iou": round(point[j], 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                         "diff_vs_unet_none": round(point[j] - point[ref], 4),
                         "diff_ci_low": round(dlo, 4), "diff_ci_high": round(dhi, 4)})
    write_csv("methods.csv", rows)
    print("\n=== U-Net (none) against threshold methods on VH: IoU [95% CI], difference with U-Net none ===")
    for split in SPLITS:
        for r in rows:
            if r["split"] == split and r["condition"] in ("none", "lee7", "median5"):
                print(f"{split:8s} {r['method']:12s} {r['condition']:10s} {r['iou']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]"
                      f" {r['diff_vs_unet_none']:+.3f} [{r['diff_ci_low']:+.3f}, {r['diff_ci_high']:+.3f}]")

    # 4. Per-chip scores (U-Net averaged over seeds) for failure analysis
    rows = []
    for split in SPLITS:
        chips = read_split(split)
        for i, chip_id in enumerate(chips):
            row = {"split": split, "chip_id": chip_id}
            counts_none = unet["none"][(split, "all")][:, i]
            tp, fp, fn = counts_none[:, 0], counts_none[:, 1], counts_none[:, 2]
            row["water_pixels"] = int(tp[0] + fn[0])
            for c in conditions:
                row[f"iou_{c}"] = round(float(np.mean(iou(unet[c][(split, "all")][:, i]))), 4)
            otsu = thresholds[("otsu", "none")][(split, "all")][0, i]
            row["iou_otsu_VH_none"] = round(float(iou(otsu)), 4)
            rows.append(row)
    write_csv("chip_scores.csv", rows)
    print("\n=== Lowest U-Net (none) chip IoU, chips with at least 1000 water pixels ===")
    candidates = sorted((r for r in rows if r["water_pixels"] >= 1000), key=lambda r: r["iou_none"])
    for r in candidates[:8]:
        print(f"{r['split']:8s} {r['chip_id']:22s} water {r['water_pixels']:6d} | U-Net none {r['iou_none']:.3f}"
              f" lee7 {r['iou_lee7']:.3f} | Otsu VH {r['iou_otsu_VH_none']:.3f}")
    print(f"\nSaved results in {OUT}/")


if __name__ == "__main__":
    main()