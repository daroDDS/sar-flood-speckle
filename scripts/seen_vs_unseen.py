"""Does the edge loss depend on whether the model has seen the flood event?

Exploratory: this comparison was added after reading the leave-one-event-out results.
Same chips (the official test split), same seeds (0 to 2), two sets of models:
  seen   = trained with other chips of the same events (results/runs)
  unseen = trained without the event (results/loeo)
Intervals: bootstrap over events and seeds, all chips pooled.

Usage (from the project root):
    python scripts/seen_vs_unseen.py
Output: results/analysis/seen_vs_unseen.csv and a table in the terminal.
"""

import numpy as np

from analyze import REGIONS, ci, iou, write_csv
from analyze_loeo import EVENTS, FILTERS, load
from event_bootstrap import draw_weights, resampled_iou


def main():
    events = [e for e in EVENTS if e != "Bolivia"]
    rows = []
    for models in ["seen", "unseen"]:
        data = {c: [load(e, c, split="test", trained_with_event=models == "seen") for e in events]
                for c in ["none"] + FILTERS}
        groups = np.concatenate([[e] * d["all"].shape[1] for e, d in zip(events, data["none"])])
        weights = draw_weights(groups)
        for region in REGIONS:
            pooled = {c: np.concatenate([d[region] for d in data[c]], axis=1) for c in data}
            base = iou(pooled["none"].sum(axis=1)).mean()
            base_samples = resampled_iou(pooled["none"], weights)
            for c in FILTERS:
                lo, hi = ci(resampled_iou(pooled[c], weights) - base_samples)
                rows.append({"models": models, "region": region, "condition": c, "iou_none": round(float(base), 4),
                             "diff": round(float(iou(pooled[c].sum(axis=1)).mean() - base), 4),
                             "low": round(lo, 4), "high": round(hi, 4)})
    write_csv("seen_vs_unseen.csv", rows)
    for r in rows:
        print(f"{r['models']:7s} {r['region']:9s} {r['condition']:10s} none {r['iou_none']:.3f}"
              f"  diff {r['diff']:+.3f} [{r['low']:+.4f}, {r['high']:+.4f}]")


if __name__ == "__main__":
    main()