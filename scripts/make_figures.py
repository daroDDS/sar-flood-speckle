"""Figures for the paper, made from the saved results (no training needed).

Every figure is saved twice in results/figures/: a PNG at 600 dpi and a vector PDF. Sizes are
the IEEE column widths (3.5 and 7.16 inches), so text stays readable without rescaling.
Titles are left out: the captions in the paper do that job.

Usage (from the project root):
    python scripts/make_figures.py
    python scripts/make_figures.py Ghana_313799 Somalia_699062     # choose the failure-case chips

    fig_tradeoff    speckle reduction (15 x 15 windows) against edge contrast kept, VV
    fig_regions     effect of each filter on thresholds and U-Net, by region, test split
    fig_unet_diff   U-Net: difference with no filter, test split and Bolivia
    fig_loeo        U-Net on held-out events: difference with no filter, one dot per seed
    fig_methods     U-Net against threshold methods, test split and Bolivia
    fig_failures    radar image, label and predictions for a few hard chips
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
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from analyze import iou
from analyze_loeo import EVENTS, load
from floodseg.data import IGNORE_INDEX, LABEL_DIR, Sen1Floods11, read_split, s1_dir_for
from floodseg.model import UNet

OUT = "results/figures"
COLUMN, PAGE = 3.5, 7.16  # inches
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # fixed series order
GRID, INK, MUTED = "#e6e6e6", "#1a1a1a", "#6b6b6b"
NAMES = {"none": "No filter", "lee3": "Lee 3×3", "lee5": "Lee 5×5", "lee7": "Lee 7×7",
         "median5": "Median 5×5", "gaussian5": "Gaussian 5×5", "bilateral5": "Bilateral 5×5"}
FILTERS = ["lee3", "lee5", "lee7", "median5", "gaussian5", "bilateral5"]
REGION_STYLE = [("all", "All pixels", BLUE, "o"), ("edge", "Edge (within 3 px)", ORANGE, "s"),
                ("interior", "Interior", AQUA, "D")]
DEFAULT_CHIPS = ["Ghana_313799", "Somalia_699062", "Sri-Lanka_450918", "Bolivia_195474"]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": MUTED, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def read(path):
    return list(csv.DictReader(open(path)))


def style(ax):
    ax.grid(True, axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, width=0.6)


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=600, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(f"{OUT}/{name}.pdf", dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def fig_tradeoff():
    enl = {r["condition"]: float(r["enl"]) for r in read("results/analysis/local_enl.csv")
           if r["band"] == "VV" and r["window"] == "15"}
    kept = {r["condition"]: float(r["edge_kept_pct"]) for r in read("results/quality.csv") if r["band"] == "VV"}
    offsets = {"none": (6, 3), "lee5": (7, -3), "median5": (-7, 4), "lee7": (-7, -3), "bilateral5": (-6, 4)}
    fig, ax = plt.subplots(figsize=(COLUMN, 2.7))
    style(ax)
    ax.grid(True, color=GRID, linewidth=0.6)
    for c in ["none"] + FILTERS:
        ax.scatter(kept[c], enl[c], s=26, color=BLUE, edgecolor="white", linewidth=0.8, zorder=3)
        dx, dy = offsets.get(c, (6, 3))
        ax.annotate(NAMES[c], (kept[c], enl[c]), textcoords="offset points", xytext=(dx, dy),
                    ha="left" if dx > 0 else "right")
    ax.set_xlabel("Edge contrast kept (% of unfiltered)")
    ax.set_ylabel("ENL of water, 15×15 windows")
    ax.set_xlim(108, 67)  # left to right = more edge loss
    ax.set_ylim(0, 25)
    fig.tight_layout(pad=0.4)
    save(fig, "fig_tradeoff")


def draw_intervals(ax, rows):
    """One line per filter and region. Filled marker = significant after Holm correction."""
    style(ax)
    ax.axvline(0, color=MUTED, linewidth=0.8, zorder=1)
    for k, (region, _, color, marker) in enumerate(REGION_STYLE):
        for i, c in enumerate(FILTERS):
            r = next(r for r in rows if r["region"] == region and r["condition"] == c)
            y = i + (k - 1) * 0.24
            ax.plot([float(r["low"]), float(r["high"])], [y, y], color=color, linewidth=1.3, zorder=2)
            filled = float(r["p_holm"]) < 0.05
            ax.scatter(float(r["diff"]), y, s=17, marker=marker, color=color if filled else "white",
                       edgecolor=color, linewidth=1.0, zorder=3)
    ax.set_yticks(range(len(FILTERS)), [NAMES[c] for c in FILTERS])
    ax.set_ylim(len(FILTERS) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    for i in range(1, len(FILTERS)):
        ax.axhline(i - 0.5, color=GRID, linewidth=0.5, zorder=0)
    ax.xaxis.set_major_locator(MaxNLocator(5))


def region_legend(fig):
    handles = [Line2D([], [], color=color, marker=marker, markersize=4, linewidth=1.3, label=label)
               for _, label, color, marker in REGION_STYLE]
    handles += [Line2D([], [], color=MUTED, marker="o", markersize=4, linewidth=0, label="significant (Holm)"),
                Line2D([], [], color=MUTED, marker="o", markersize=4, linewidth=0, markerfacecolor="white",
                       label="not significant")]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, columnspacing=1.4, handletextpad=0.5)


def fig_regions():
    unet = [r for r in read("results/analysis/event_bootstrap.csv") if r["split"] == "test"]
    vh = [r for r in read("results/analysis/threshold_regions.csv") if r["split"] == "test" and r["band"] == "VH"]
    panels = [("Otsu, VH", [r for r in vh if r["method"] == "otsu"]),
              ("Supervised threshold, VH", [r for r in vh if r["method"] == "best"]), ("U-Net", unet)]
    fig, axes = plt.subplots(1, 3, figsize=(PAGE, 3.3), sharey=True, sharex=True)
    for ax, (title, rows) in zip(axes, panels):
        draw_intervals(ax, rows)
        ax.set_title(title, loc="left")
    fig.supxlabel("Change in IoU against no filter (95% interval)", fontsize=7.5)
    region_legend(fig)
    fig.tight_layout(pad=0.4, w_pad=1.0, rect=(0, 0, 1, 0.92))
    save(fig, "fig_regions")


def fig_unet_diff():
    rows = read("results/analysis/event_bootstrap.csv")
    fig, axes = plt.subplots(1, 2, figsize=(PAGE, 3.3), sharey=True)
    for ax, split, title in zip(axes, ["test", "bolivia"],
                                ["Test split (seen events)", "Bolivia (unseen event, 15 chips)"]):
        draw_intervals(ax, [r for r in rows if r["split"] == split])
        ax.set_title(title, loc="left")
        ax.set_xlabel("Change in IoU against no filter (95% interval)")
    region_legend(fig)
    fig.tight_layout(pad=0.4, w_pad=1.5, rect=(0, 0, 1, 0.92))
    save(fig, "fig_unet_diff")


def fig_loeo():
    summary = {(r["region"], r["condition"]): r for r in read("results/analysis/loeo_summary.csv")}
    series = [("lee5", BLUE, "o"), ("gaussian5", ORANGE, "s")]
    fig, axes = plt.subplots(1, 2, figsize=(PAGE, 3.9), sharey=True)
    for ax, region, title in zip(axes, ["all", "edge"], ["All pixels", "Edge pixels (within 3 px)"]):
        style(ax)
        ax.axvline(0, color=MUTED, linewidth=0.8, zorder=1)
        for i, event in enumerate(EVENTS):
            none = iou(load(event, "none")[region].sum(axis=1))
            for k, (c, color, marker) in enumerate(series):
                diff = iou(load(event, c)[region].sum(axis=1)) - none
                y = i + (k - 0.5) * 0.34
                ax.scatter(diff, [y] * len(diff), s=7, color=color, alpha=0.45, linewidth=0, zorder=2)
                ax.scatter(diff.mean(), y, s=22, marker=marker, color=color, edgecolor="white", linewidth=0.6, zorder=3)
        for k, (c, color, marker) in enumerate(series):
            r = summary[(region, c)]
            y = len(EVENTS) + (k - 0.5) * 0.34
            ax.plot([float(r["low"]), float(r["high"])], [y, y], color=color, linewidth=1.5, zorder=2)
            ax.scatter(float(r["mean_diff"]), y, s=26, marker=marker, color=color, edgecolor="white", linewidth=0.6, zorder=3)
        ax.axhline(len(EVENTS) - 0.5, color=MUTED, linewidth=0.8)
        ax.set_yticks(range(len(EVENTS) + 1), [e.replace("-", " ") for e in EVENTS] + ["Mean (95% interval)"])
        ax.set_ylim(len(EVENTS) + 0.5, -0.5)
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Change in IoU against no filter")
        ax.xaxis.set_major_locator(MaxNLocator(5))
    handles = [Line2D([], [], color=color, marker=marker, markersize=4.5, linewidth=0, label=f"{NAMES[c]}, mean of 3 seeds")
               for c, color, marker in series]
    handles.append(Line2D([], [], color=MUTED, marker="o", markersize=2.6, linewidth=0, alpha=0.6, label="single seed"))
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(pad=0.4, w_pad=1.5, rect=(0, 0, 1, 0.94))
    save(fig, "fig_loeo")


def fig_methods():
    rows = {(r["split"], r["method"], r["condition"]): r for r in read("results/analysis/final_iou.csv")}
    methods = [("unet", "U-Net"), ("best", "Supervised VH"), ("otsu", "Otsu VH")]
    lines = [(m, c, f"{name}, {NAMES[c][0].lower() + NAMES[c][1:] if c == 'none' else NAMES[c]}")
             for m, name in methods for c in ["none", "median5", "lee7"]]
    fig, ax = plt.subplots(figsize=(COLUMN, 3.5))
    style(ax)
    for k, (split, label, color, marker) in enumerate([("test", "Test split", BLUE, "o"), ("bolivia", "Bolivia", ORANGE, "s")]):
        for i, (m, c, _) in enumerate(lines):
            r = rows[(split, m, c)]
            y = i + (k - 0.5) * 0.34
            ax.plot([float(r["low"]), float(r["high"])], [y, y], color=color, linewidth=1.3)
            ax.scatter(float(r["iou"]), y, s=20, marker=marker, color=color, edgecolor="white", linewidth=0.6, zorder=3,
                       label=label if i == 0 else None)
    for y in (2.5, 5.5):
        ax.axhline(y, color=GRID, linewidth=0.8)
    ax.set_yticks(range(len(lines)), [text for _, _, text in lines])
    ax.set_ylim(len(lines) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Water IoU (95% interval)")
    fig.legend(loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(pad=0.4, rect=(0, 0, 1, 0.94))
    save(fig, "fig_methods")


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
    titles = ["VV (dB)", "Label", "U-Net, no filter", "U-Net, Lee 7×7", "Otsu VH, no filter"]
    fig, axes = plt.subplots(len(chips), 5, figsize=(PAGE, 1.5 * len(chips) + 0.15), squeeze=False)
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
        row[0].set_ylabel(chip_id, fontsize=7)
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color(GRID)
    for ax, t in zip(axes[0], titles):
        ax.set_title(t, fontsize=8)
    fig.tight_layout(pad=0.3, w_pad=0.4, h_pad=0.4)
    save(fig, "fig_failures")


if __name__ == "__main__":
    fig_tradeoff()
    fig_regions()
    fig_unet_diff()
    fig_loeo()
    fig_methods()
    fig_failures(sys.argv[1:] or DEFAULT_CHIPS)
    print(f"Saved 6 figures in {OUT}/ (PNG at 600 dpi and PDF)")