"""U-Net IoU per flood event, with and without filtering.

Pooled IoU is dominated by events with large water bodies. This table shows each event on its
own: IoU without filtering, and the change with each filter (mean over seeds). It also counts
in how many of the seeds the filter scored lower than 'none' with the same seed.

These are descriptive numbers: each event has only 4 to 15 chips, so no significance is claimed.

Usage (from the project root):
    python scripts/event_table.py
Output: results/analysis/event_table.csv and a table in the terminal.
"""

import numpy as np

from analyze import SPLITS, iou, load_unet_counts, write_csv
from floodseg.data import read_split
from floodseg.filters import CONDITIONS


def main():
    unet = load_unet_counts()
    filters = [c for c in CONDITIONS if c in unet and c != "none"]
    rows = []
    for split in SPLITS:
        events = np.array([c.rsplit("_", 1)[0] for c in read_split(split)])
        total_water = unet["none"][(split, "all")][0][:, [0, 2]].sum()
        for event in np.unique(events):
            chosen = events == event
            # IoU of each seed on this event: (seeds,)
            none = iou(unet["none"][(split, "all")][:, chosen].sum(axis=1))
            water = unet["none"][(split, "all")][0][chosen][:, [0, 2]].sum()
            row = {"split": split, "event": event, "n_chips": int(chosen.sum()),
                   "water_share_pct": round(100 * float(water / total_water), 1),
                   "iou_none": round(float(none.mean()), 4)}
            for c in filters:
                diff = iou(unet[c][(split, "all")][:, chosen].sum(axis=1)) - none
                row[f"diff_{c}"] = round(float(diff.mean()), 4)
                row[f"seeds_lower_{c}"] = int((diff < 0).sum())
            rows.append(row)
    write_csv("event_table.csv", rows)

    print("Change in IoU against 'none' (in brackets: seeds out of 5 where the filter is lower)")
    print(f"{'event':10s} {'chips':>5s} {'water%':>6s} {'none':>6s}" + "".join(f"{c:>13s}" for c in filters))
    for r in rows:
        print(f"{r['event']:10s} {r['n_chips']:5d} {r['water_share_pct']:6.1f} {r['iou_none']:6.3f}"
              + "".join(f"{r[f'diff_{c}']:+9.3f} ({r[f'seeds_lower_{c}']})" for c in filters))


if __name__ == "__main__":
    main()