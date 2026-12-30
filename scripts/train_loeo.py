"""Leave-one-event-out: train a U-Net without one flood event, then test it on that event.

Same model, loss, training budget and seeds as scripts/train.py. Only the data change:
  training   = official training chips, minus every chip of the held-out event
  validation = official validation chips, minus every chip of the held-out event
  testing    = every chip of the held-out event, whatever its official split
Clip limits, mean and std are recomputed from the reduced training set, so nothing from the
held-out event reaches the model.

Bolivia is already absent from the official training and validation splits, so its runs are
the ones in results/runs and need no new training.

Usage (from the project root):
    python scripts/train_loeo.py --event Ghana --condition none --seed 0
    python scripts/train_loeo.py --event Ghana --condition none --seed 0 --epochs 2   # quick check
Output in results/loeo/<event>_<condition>_seed<seed>/ (results/loeo_check/ if epochs is not 50):
    config.json, history.csv, per_chip.csv, metrics.json (written last = run finished),
    best.pt (not committed)
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from evaluate import chip_counts, load_label, region_masks, write_csv
from floodseg.data import Sen1Floods11, compute_band_stats, load_band_stats, read_split, s1_dir_for
from floodseg.losses import ce_dice_loss
from floodseg.metrics import scores
from floodseg.model import UNet
from floodseg.utils import get_device, set_seed
from train import evaluate

FULL_EPOCHS = 50


def event_of(chip_id):
    return chip_id.rsplit("_", 1)[0]


class ChipList(Sen1Floods11):
    """The usual dataset, but for a given list of chips and given normalisation statistics."""

    def __init__(self, chip_ids, condition, stats_path, augment=False, crop=None):
        self.chip_ids = list(chip_ids)
        self.condition = condition
        self.s1_dir = s1_dir_for(condition)
        self.augment = augment
        self.crop = crop
        self.low, self.high, self.mean, self.std = load_band_stats(stats_path)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--event", required=True, help="held-out flood event, e.g. Ghana")
    p.add_argument("--condition", default="none")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=FULL_EPOCHS)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--crop", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=2)
    return p.parse_args()


def main():
    args = parse_args()
    official = {split: read_split(split) for split in ["train", "valid", "test", "bolivia"]}
    train_chips = [c for c in official["train"] if event_of(c) != args.event]
    valid_chips = [c for c in official["valid"] if event_of(c) != args.event]
    held_out = [(split, c) for split, chips in official.items() for c in chips if event_of(c) == args.event]
    if not held_out:
        raise SystemExit(f"Unknown event: {args.event}")
    assert not {c for _, c in held_out} & set(train_chips + valid_chips)

    set_seed(args.seed)
    device = get_device()
    folder = "loeo" if args.epochs == FULL_EPOCHS else "loeo_check"
    run_dir = Path("results") / folder / f"{args.event}_{args.condition}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(
        {**vars(args), "n_train": len(train_chips), "n_valid": len(valid_chips), "n_held_out": len(held_out)}, indent=2))

    stats_path = run_dir / "band_stats.json"
    stats_path.write_text(json.dumps(compute_band_stats(train_chips, s1_dir_for(args.condition)), indent=2))

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        ChipList(train_chips, args.condition, stats_path, augment=True, crop=args.crop),
        batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        generator=generator, persistent_workers=args.workers > 0,
    )
    valid_loader = DataLoader(ChipList(valid_chips, args.condition, stats_path), batch_size=4,
                              num_workers=args.workers)

    model = UNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    print(f"held out: {args.event} | {args.condition} seed {args.seed} on {device} | "
          f"{len(train_chips)} train, {len(valid_chips)} valid, {len(held_out)} held-out chips")

    history, best_iou, best_epoch = [], -1.0, 0
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        model.train()
        losses = []
        for batch in train_loader:
            image, label = batch["image"].to(device), batch["label"].to(device)
            loss = ce_dice_loss(model(image), label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()

        val = evaluate(model, valid_loader, device)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        **{f"val_{k}": v for k, v in val.items()}})
        improved = val["iou"] > best_iou
        if improved:
            best_iou, best_epoch = val["iou"], epoch
            torch.save(model.state_dict(), run_dir / "best.pt")
        print(f"epoch {epoch:3d} | loss {history[-1]['train_loss']:.4f} | val IoU {val['iou']:.4f}"
              f" | {time.perf_counter() - start:5.1f} s{'  *' if improved else ''}", flush=True)
    write_csv(run_dir / "history.csv", history)

    # The held-out event is used here for the first time, with the epoch chosen on validation
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    model.eval()
    dataset = ChipList([c for _, c in held_out], args.condition, stats_path)
    rows, total = [], np.zeros(4, dtype=np.int64)
    for i, (split, chip_id) in enumerate(held_out):
        item = dataset[i]
        with torch.no_grad():
            pred = model(item["image"][None].to(device)).argmax(dim=1)[0].cpu().numpy() == 1
        for row in chip_counts(pred, item["label"].numpy(), region_masks(load_label(chip_id))):
            rows.append({"split": split, "chip_id": chip_id, **row})
            if row["region"] == "all":
                total += [row[k] for k in ("tp", "fp", "fn", "tn")]
    write_csv(run_dir / "per_chip.csv", rows)

    result = scores(total)
    (run_dir / "metrics.json").write_text(json.dumps(
        {"event": args.event, "condition": args.condition, "seed": args.seed, "best_epoch": best_epoch,
         "valid_iou": best_iou, "held_out": result}, indent=2))
    print(f"Best epoch {best_epoch} | valid IoU {best_iou:.3f} | held-out {args.event} IoU {result['iou']:.3f}")


if __name__ == "__main__":
    main()