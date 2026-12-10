"""Figures for the paper, made from the saved results (no training needed).

Usage (from the project root):
    python scripts/make_figures.py
    python scripts/make_figures.py Ghana_313799 Somalia_699062     # choose the failure-case chips

Output in results/figures/:
    fig_tradeoff.png      speckle reduction against edge contrast kept (from quality.csv)
    fig_unet_diff.png     U-Net: difference with 'none' and 95% CI, all / edge / interior pixels
    fig_methods.png       U-Net against threshold methods, test and Bolivia, with 95% CI
    fig_failures.png      radar image, label and predictions for a few hard chips
"""

import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch
from matplotlib.colors import ListedColormap
from matplotlib.ticker import MaxNLocator

from floodseg.data import IGNORE_INDEX, LABEL_DIR, Sen1Floods11, read_split, s1_dir_for
from floodseg.model import UNet

OUT = "results/figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # fixed series order
GRID, INK, MUTED = "#e6e6e6", "#1a1a1a", "#6b6b6b"
FILTERS = ["lee3", "lee5", "lee7", "median5", "gaussian5", "bilateral5"]
DEFAULT_CHIPS = ["Ghana_313799", "Somalia_699062", "Sri-Lanka_450918", "Bolivia_195474"]

plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False})


def read(path):
    return list(csv.DictReader(open(path)))


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_tradeoff():
    rows = [r for r in read("results/quality.csv") if r["band"] == "VV"]
    fig, ax = plt.subplots(figsize=(5, 3.6))
    style(ax)
    for r in rows:
        x, y = float(r["edge_kept_pct"]), float(r["enl_water"])
        ax.scatter(x, y, s=40, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(r["condition"], (x, y), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xlabel("Edge contrast kept (% of unfiltered)")
    ax.set_ylabel("ENL of water interior (higher = less speckle)")
    ax.set_title("Speckle reduction vs edge preservation (VV, median over chips)", loc="left", fontsize=10)
    ax.margins(x=0.12, y=0.12)
    ax.invert_xaxis()  # left to right = more edge loss
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_tradeoff.png", dpi=200)
    plt.close(fig)


def fig_unet_diff():
    rows = read("results/analysis/unet_conditions.csv")
    regions = [("all", "All pixels", BLUE), ("edge", "Edge (≤3 px from boundary)", ORANGE),
               ("interior", "Interior", AQUA)]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True)
    for ax, split, title in zip(axes, ["test", "bolivia"], ["Test (seen events)", "Bolivia (unseen event)"]):
        style(ax)
        ax.axvline(0, color=MUTED, linewidth=1)
        for k, (region, label, color) in enumerate(regions):
            for i, c in enumerate(FILTERS):
                r = next(r for r in rows if r["split"] == split and r["region"] == region and r["condition"] == c)
                y = i + (k - 1) * 0.22
                d, lo, hi = float(r["diff_vs_none"]), float(r["diff_ci_low"]), float(r["diff_ci_high"])
                ax.plot([lo, hi], [y, y], color=color, linewidth=2, solid_capstyle="round")
                ax.scatter(d, y, s=36, color=color, edgecolor="white", linewidth=1.5, zorder=3,
                           label=label if i == 0 else None)
        ax.set_yticks(range(len(FILTERS)), FILTERS)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("IoU difference with no filter (95% CI)")
        ax.xaxis.set_major_locator(MaxNLocator(5))
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.92), ncol=3, frameon=False, fontsize=8)
    fig.suptitle("U-Net: effect of each filter compared with no filtering (5 seeds, paired bootstrap)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(f"{OUT}/fig_unet_diff.png", dpi=200)
    plt.close(fig)


def fig_methods():
    rows = read("results/analysis/methods.csv")
    methods = [("U-Net", "none", "U-Net, no filter"), ("U-Net", "lee7", "U-Net, Lee 7x7"),
               ("best_VH", "none", "Supervised threshold VH, no filter"),
               ("best_VH", "lee7", "Supervised threshold VH, Lee 7x7"),
               ("otsu_VH", "none", "Otsu VH, no filter"), ("otsu_VH", "lee7", "Otsu VH, Lee 7x7")]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    style(ax)
    for k, (split, label, color) in enumerate([("test", "Test (seen events)", BLUE),
                                               ("bolivia", "Bolivia (unseen event)", ORANGE)]):
        for i, (m, c, _) in enumerate(methods):
            r = next(r for r in rows if r["split"] == split and r["method"] == m and r["condition"] == c)
            y = i + (k - 0.5) * 0.3
            ax.plot([float(r["ci_low"]), float(r["ci_high"])], [y, y], color=color, linewidth=2,
                    solid_capstyle="round")
            ax.scatter(float(r["iou"]), y, s=36, color=color, edgecolor="white", linewidth=1.5, zorder=3,
                       label=label if i == 0 else None)
    ax.set_yticks(range(len(methods)), [m[2] for m in methods])
    ax.invert_yaxis()
    ax.set_xlabel("Water IoU (95% CI)")
    ax.set_title("U-Net against threshold methods", loc="left", fontsize=10, pad=24)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_methods.png", dpi=200)
    plt.close(fig)


def unet_prediction(condition, chip_id, split):
    dataset = Sen1Floods11(split, condition)
    item = dataset[dataset.chip_ids.index(chip_id)]
    model = UNet()
    model.load_state_dict(torch.load(f"results/runs/{condition}_seed0/best.pt", map_location="cpu"))
    model.eval()
    with torch.no_grad():
        return model(item["image"][None]).argmax(dim=1)[0].numpy()


def fig_failures(chips):
    otsu_vh = next(float(r["threshold_db"]) for r in read("results/threshold.csv")
                   if r["condition"] == "none" and r["band"] == "VH" and r["method"] == "otsu")
    split_of = {c: s for s in ["test", "bolivia"] for c in read_split(s)}
    mask_cmap = ListedColormap(["#d9d9d9", "#ffffff", BLUE])  # -1 no data, 0 land, 1 water
    titles = ["VV (dB)", "Label", "U-Net, no filter", "U-Net, Lee 7x7", "Otsu VH, no filter"]
    fig, axes = plt.subplots(len(chips), 5, figsize=(10, 2.1 * len(chips)), squeeze=False)
    for row, chip_id in zip(axes, chips):
        with rasterio.open(s1_dir_for("none") / f"{chip_id}_S1Hand.tif") as src:
            image = src.read()
        with rasterio.open(LABEL_DIR / f"{chip_id}_LabelHand.tif") as src:
            label = src.read(1)
        missing = (label == IGNORE_INDEX) | ~np.isfinite(image).all(axis=0)
        preds = [unet_prediction("none", chip_id, split_of[chip_id]),
                 unet_prediction("lee7", chip_id, split_of[chip_id]),
                 (image[1] < otsu_vh).astype(int)]
        row[0].imshow(image[0], cmap="gray", vmin=-25, vmax=0)
        row[1].imshow(label, cmap=mask_cmap, vmin=-1, vmax=1, interpolation="nearest")
        for ax, p in zip(row[2:], preds):
            ax.imshow(np.where(missing, -1, p), cmap=mask_cmap, vmin=-1, vmax=1, interpolation="nearest")
        row[0].set_ylabel(chip_id, fontsize=8)
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color(GRID)
    for ax, t in zip(axes[0], titles):
        ax.set_title(t, fontsize=9)
    fig.suptitle("Failure cases (blue = water, grey = no data; U-Net = seed 0)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_failures.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fig_tradeoff()
    fig_unet_diff()
    fig_methods()
    fig_failures(sys.argv[1:] or DEFAULT_CHIPS)
    print(f"Saved 4 figures in {OUT}/")