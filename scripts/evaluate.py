"""Per-chip evaluation of every trained U-Net and of the threshold baselines.

For every chip of the test and Bolivia splits, counts TP, FP, FN, TN for water in 3 regions:
  all      : every valid pixel
  edge     : pixels within 3 pixels of a land-water boundary in the label
  interior : valid pixels farther away from any boundary
With these counts we can compute confidence intervals (bootstrap over chips), boundary
metrics and find failure cases, without running the models again.

Usage (from the project root):
    python scripts/evaluate.py
Output:
    results/runs/<run>/per_chip.csv     one per trained U-Net
    results/threshold_per_chip.csv      Otsu and supervised thresholds, every condition and band
Runs that already have per_chip.csv are skipped, so the script can be restarted.
"""

import csv
import json
import time
from pathlib import Path

import numpy as np
import rasterio
import torch

from floodseg.data import BANDS, IGNORE_INDEX, LABEL_DIR, Sen1Floods11, read_split, s1_dir_for
from floodseg.metrics import confusion
from floodseg.model import UNet
from floodseg.quality import regions
from floodseg.utils import get_device

SPLITS = ["test", "bolivia"]
COUNTS = ["tp", "fp", "fn", "tn"]


def load_label(chip_id):
    """Label with -1 also where the original radar image is missing (same rule as the loader)."""
    with rasterio.open(LABEL_DIR / f"{chip_id}_LabelHand.tif") as src:
        label = src.read(1).astype(np.int64)
    with rasterio.open(s1_dir_for("none") / f"{chip_id}_S1Hand.tif") as src:
        missing = ~np.isfinite(src.read()).all(axis=0)
    label[missing] = IGNORE_INDEX
    return label


def region_masks(label):
    m = regions(label, label == IGNORE_INDEX, edge_width=3)
    edge = m["water_edge"] | m["land_edge"]
    valid = label != IGNORE_INDEX
    return {"all": valid, "edge": edge, "interior": valid & ~edge}


def chip_counts(pred, label, masks):
    """One row of counts per region."""
    rows = []
    for region, mask in masks.items():
        counts = confusion(pred, np.where(mask, label, IGNORE_INDEX))
        rows.append({"region": region, **dict(zip(COUNTS, counts.tolist()))})
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    start = time.perf_counter()
    labels, masks = {}, {}
    for split in SPLITS:
        for chip_id in read_split(split):
            labels[chip_id] = load_label(chip_id)
            masks[chip_id] = region_masks(labels[chip_id])
    print(f"Masks ready for {len(masks)} chips ({time.perf_counter() - start:.0f} s)")

    # 1. U-Nets
    device = get_device()
    for run_dir in sorted(Path("results/runs").glob("*_seed*")):
        out_path = run_dir / "per_chip.csv"
        if out_path.exists() or not (run_dir / "best.pt").exists():
            continue
        condition = json.loads((run_dir / "config.json").read_text())["condition"]
        model = UNet().to(device)
        model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
        model.eval()
        rows = []
        for split in SPLITS:
            dataset = Sen1Floods11(split, condition)
            for i in range(len(dataset)):
                item = dataset[i]
                with torch.no_grad():
                    logits = model(item["image"][None].to(device))
                pred = logits.argmax(dim=1)[0].cpu().numpy() == 1
                for row in chip_counts(pred, item["label"].numpy(), masks[item["chip_id"]]):
                    rows.append({"split": split, "chip_id": item["chip_id"], **row})
        write_csv(out_path, rows)
        print(f"{run_dir.name}: saved {out_path} ({time.perf_counter() - start:.0f} s)")

    # 2. Threshold baselines, with the thresholds fitted on training data by run_threshold.py
    out_path = Path("results/threshold_per_chip.csv")
    if not out_path.exists():
        thresholds = list(csv.DictReader(open("results/threshold.csv")))
        rows = []
        for condition in sorted({t["condition"] for t in thresholds}):
            for split in SPLITS:
                for chip_id in read_split(split):
                    with rasterio.open(s1_dir_for(condition) / f"{chip_id}_S1Hand.tif") as src:
                        image = src.read()
                    for t in (t for t in thresholds if t["condition"] == condition):
                        band = image[BANDS.index(t["band"])]
                        pred = band < float(t["threshold_db"])  # NaN < x is False; those pixels are -1 anyway
                        for row in chip_counts(pred, labels[chip_id], masks[chip_id]):
                            rows.append({"condition": condition, "band": t["band"], "method": t["method"],
                                         "split": split, "chip_id": chip_id, **row})
        write_csv(out_path, rows)
        print(f"Thresholds: saved {out_path} ({time.perf_counter() - start:.0f} s)")

    print("Evaluation finished.")


if __name__ == "__main__":
    main()