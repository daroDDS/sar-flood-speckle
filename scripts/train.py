"""Train one U-Net for one condition and one seed, then evaluate it on test and Bolivia.

Usage (from the project root):
    python scripts/train.py --condition none --seed 0
    python scripts/train.py --condition lee5 --seed 1
    python scripts/train.py --condition none --seed 0 --epochs 2      # quick check

Output in results/runs/<condition>_seed<seed>/:
    history.csv   loss and validation scores per epoch
    best.pt       weights of the epoch with the best validation IoU (not committed)
    metrics.json  final scores of that model on valid, test and Bolivia
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from floodseg.data import Sen1Floods11
from floodseg.losses import ce_dice_loss
from floodseg.metrics import confusion, scores
from floodseg.model import UNet
from floodseg.utils import get_device, set_seed


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--condition", default="none")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=60, help="maximum number of epochs")
    p.add_argument("--patience", type=int, default=10, help="stop after this many epochs without improvement")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--crop", type=int, default=256, help="random training crop size")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=2)
    return p.parse_args()


@torch.no_grad()
def evaluate(model, loader, device):
    """Pooled water scores of the model on full 512 x 512 chips."""
    model.eval()
    counts = np.zeros(4, dtype=np.int64)
    for batch in loader:
        pred = model(batch["image"].to(device)).argmax(dim=1).cpu().numpy()
        counts += confusion(pred == 1, batch["label"].numpy())
    return scores(counts)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    run_dir = Path("results/runs") / f"{args.condition}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    generator = torch.Generator().manual_seed(args.seed)  # same shuffling order for the same seed
    train_loader = DataLoader(
        Sen1Floods11("train", args.condition, augment=True, crop=args.crop),
        batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        generator=generator, persistent_workers=args.workers > 0,
    )
    eval_loaders = {
        split: DataLoader(Sen1Floods11(split, args.condition), batch_size=4, num_workers=args.workers)
        for split in ["valid", "test", "bolivia"]
    }

    model = UNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    print(f"{args.condition} seed {args.seed} on {device} | "
          f"{sum(p.numel() for p in model.parameters()):,} parameters")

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

        val = evaluate(model, eval_loaders["valid"], device)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        **{f"val_{k}": v for k, v in val.items()}})
        improved = val["iou"] > best_iou
        if improved:
            best_iou, best_epoch = val["iou"], epoch
            torch.save(model.state_dict(), run_dir / "best.pt")
        print(f"epoch {epoch:3d} | loss {history[-1]['train_loss']:.4f} | val IoU {val['iou']:.4f}"
              f" | {time.perf_counter() - start:5.1f} s{'  *' if improved else ''}")
        if epoch - best_epoch >= args.patience:
            print(f"Early stop: no improvement for {args.patience} epochs.")
            break

    with open(run_dir / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    # Final evaluation of the best model (chosen on validation only)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    metrics = {"condition": args.condition, "seed": args.seed, "best_epoch": best_epoch}
    for split, loader in eval_loaders.items():
        metrics[split] = evaluate(model, loader, device)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Best epoch {best_epoch} | " + " | ".join(
        f"{s} IoU {metrics[s]['iou']:.3f} F1 {metrics[s]['f1']:.3f}" for s in eval_loaders))


if __name__ == "__main__":
    main()