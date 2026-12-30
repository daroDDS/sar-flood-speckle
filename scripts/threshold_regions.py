"""Filter effect on the threshold methods, near water boundaries and inside.

For Otsu and the supervised threshold ("best"), on VV and VH: IoU with each filter minus IoU
without filtering, for all pixels, edge pixels and interior pixels.

Same rules as scripts/event_bootstrap.py: whole flood events are resampled on the test split,
single chips on Bolivia (one event only). Thresholds have no training seeds.
Multiple testing: 2 methods x 2 bands x 6 filters x 3 regions x 2 splits = 144 comparisons,
corrected with Holm's method.

Usage (from the project root):
    python scripts/threshold_regions.py
Output: results/analysis/threshold_regions.csv and a table in the terminal.
"""

from analyze import REGIONS, SPLITS, ci, iou, load_threshold_counts, write_csv
from event_bootstrap import draw_weights, holm, p_value, resampled_iou
from floodseg.data import BANDS, read_split
from floodseg.filters import CONDITIONS

METHODS = ["otsu", "best"]


def main():
    filters = [c for c in CONDITIONS if c != "none"]
    rows, p_values = [], []
    for split in SPLITS:
        chips = read_split(split)
        events = [c.rsplit("_", 1)[0] for c in chips]
        level = "event" if len(set(events)) > 1 else "chip"
        weights = draw_weights(events if level == "event" else chips)
        for band in BANDS:
            counts = load_threshold_counts(band)
            for method in METHODS:
                for region in REGIONS:
                    none = counts[(method, "none")][(split, region)]
                    none_iou = float(iou(none.sum(axis=1)).mean())
                    none_samples = resampled_iou(none, weights)
                    for c in filters:
                        filtered = counts[(method, c)][(split, region)]
                        filtered_iou = float(iou(filtered.sum(axis=1)).mean())
                        diff = resampled_iou(filtered, weights) - none_samples
                        lo, hi = ci(diff)
                        p_values.append(p_value(diff))
                        rows.append({"split": split, "band": band, "method": method,
                                     "region": region, "condition": c, "level": level,
                                     "iou_none": round(none_iou, 4),
                                     "iou_filter": round(filtered_iou, 4),
                                     "diff": round(filtered_iou - none_iou, 4),
                                     "low": round(lo, 4), "high": round(hi, 4)})
    for r, p, adjusted in zip(rows, p_values, holm(p_values)):
        r["p"], r["p_holm"] = round(p, 4), round(float(adjusted), 4)
    write_csv("threshold_regions.csv", rows)

    print(f"{'split':8s} {'band':4s} {'method':6s} {'region':9s} {'filter':11s} {'none':>6s}"
          f" {'filt.':>6s} {'diff':>7s}  {'95% CI':>18s} {'p':>7s} {'p_holm':>7s}")
    for r in rows:
        mark = " **" if r["p_holm"] < 0.05 else " *" if r["p"] < 0.05 else ""
        print(f"{r['split']:8s} {r['band']:4s} {r['method']:6s} {r['region']:9s} {r['condition']:11s}"
              f" {r['iou_none']:6.3f} {r['iou_filter']:6.3f} {r['diff']:+7.3f}"
              f"  [{r['low']:+.4f}, {r['high']:+.4f}] {r['p']:7.4f} {r['p_holm']:7.4f}{mark}")
    print("*  = p < 0.05 before correction    ** = p < 0.05 after Holm correction (144 tests)")

    print("\nSummary: filters with a gain / a loss that survives correction (out of 6)")
    for split in SPLITS:
        for band in BANDS:
            for method in METHODS:
                cells = []
                for region in REGIONS:
                    group = [r for r in rows if (r["split"], r["band"], r["method"], r["region"])
                             == (split, band, method, region) and r["p_holm"] < 0.05]
                    gains = sum(r["diff"] > 0 for r in group)
                    cells.append(f"{region} +{gains}/-{len(group) - gains}")
                print(f"{split:8s} {band} {method:5s} " + "   ".join(cells))


if __name__ == "__main__":
    main()