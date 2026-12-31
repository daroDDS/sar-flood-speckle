"""One consistent set of intervals for the paper, and the pilot table.

1. Water IoU of the U-Net and of the VH thresholds, for every filter.
2. U-Net without filtering minus each threshold method. 2 methods x 7 conditions x 2 splits
   = 28 comparisons, corrected with Holm's method.
   Test split: whole flood events are resampled. Bolivia: single chips (one event only).
3. Pilot (early stopping, 3 seeds) against the final protocol (5 seeds): change in IoU with
   each filter.

Usage (from the project root):
    python scripts/final_intervals.py
Output: results/analysis/final_iou.csv, unet_vs_thresholds.csv, pilot.csv and tables in the terminal.
"""

import csv

from analyze import SPLITS, ci, iou, load_threshold_counts, load_unet_counts, write_csv
from event_bootstrap import draw_weights, holm, p_value, resampled_iou
from floodseg.data import read_split
from floodseg.filters import CONDITIONS


def main():
    unet = load_unet_counts()
    vh = load_threshold_counts("VH")
    models = {("unet", c): unet[c] for c in CONDITIONS}
    models.update({(m, c): vh[(m, c)] for m in ["otsu", "best"] for c in CONDITIONS})

    absolute, against, p_values = [], [], []
    for split in SPLITS:
        chips = read_split(split)
        events = [c.rsplit("_", 1)[0] for c in chips]
        level = "event" if len(set(events)) > 1 else "chip"
        weights = draw_weights(events if level == "event" else chips)
        samples = {}
        points = {}
        for key, counts in models.items():
            x = counts[(split, "all")]
            samples[key] = resampled_iou(x, weights)
            points[key] = float(iou(x.sum(axis=1)).mean())
            lo, hi = ci(samples[key])
            absolute.append({"split": split, "level": level, "method": key[0], "condition": key[1],
                             "iou": round(points[key], 4), "low": round(lo, 4), "high": round(hi, 4)})
        for key in models:
            if key[0] == "unet":
                continue
            diff = samples[("unet", "none")] - samples[key]
            lo, hi = ci(diff)
            p_values.append(p_value(diff))
            against.append({"split": split, "level": level, "method": key[0], "condition": key[1],
                            "diff": round(points[("unet", "none")] - points[key], 4),
                            "low": round(lo, 4), "high": round(hi, 4)})
    for r, p, adjusted in zip(against, p_values, holm(p_values)):
        r["p"], r["p_holm"] = round(p, 4), round(float(adjusted), 4)

    pilot = []
    tables = {name: {r["condition"]: r for r in csv.DictReader(open(f"results/{folder}/summary.csv"))}
              for name, folder in [("pilot", "runs_v1"), ("final", "runs")]}
    for c in CONDITIONS:
        row = {"condition": c}
        for split in SPLITS:
            for name, t in tables.items():
                value = float(t[c][f"{split}_iou_mean"])
                row[f"{split}_{name}"] = round(value, 4)
                row[f"{split}_{name}_diff"] = round(value - float(t["none"][f"{split}_iou_mean"]), 4)
        pilot.append(row)
    write_csv("final_iou.csv", absolute)
    write_csv("unet_vs_thresholds.csv", against)
    write_csv("pilot.csv", pilot)

    print("Water IoU [95% interval]")
    for split in SPLITS:
        print(f"\n{split:12s} {'U-Net':>22s} {'Otsu VH':>22s} {'supervised VH':>22s}")
        for c in CONDITIONS:
            cells = [next(r for r in absolute if (r["split"], r["method"], r["condition"]) == (split, m, c))
                     for m in ["unet", "otsu", "best"]]
            print(f"{c:12s} " + " ".join(f"{r['iou']:6.3f} [{r['low']:.3f}, {r['high']:.3f}]" for r in cells))
    print("\nU-Net without filtering minus threshold method (** = p < 0.05 after Holm correction, 28 tests)")
    for r in against:
        mark = " **" if r["p_holm"] < 0.05 else " *" if r["p"] < 0.05 else ""
        print(f"{r['split']:8s} {r['method']:5s} {r['condition']:11s} {r['diff']:+7.3f}"
              f" [{r['low']:+.3f}, {r['high']:+.3f}] {r['p']:7.4f} {r['p_holm']:7.4f}{mark}")
    print("\nPilot against final protocol: change in U-Net IoU against 'none'")
    print(f"{'filter':11s} {'test pilot':>10s} {'final':>7s} {'Bolivia pilot':>14s} {'final':>7s}")
    for r in pilot[1:]:
        print(f"{r['condition']:11s} {r['test_pilot_diff']:+10.3f} {r['test_final_diff']:+7.3f}"
              f" {r['bolivia_pilot_diff']:+14.3f} {r['bolivia_final_diff']:+7.3f}")


if __name__ == "__main__":
    main()