"""Analysis of the leave-one-event-out experiment (written before its results were read).

The unit of analysis is the flood event: 11 events, each scored by models that never saw it.
Bolivia comes from results/runs (seeds 0 to 2), the ten other events from results/loeo.

1. Main result. For every event: IoU with a filter minus IoU without, pooled over the chips of
   the event and averaged over seeds. Then the mean over the 11 events, every event counting
   the same, with a 95% t-interval and an exact sign-flip test (all 2^11 sign patterns).
   2 filters x 3 regions = 6 tests, corrected with Holm's method.
2. Secondary result. The same difference with all chips of all events pooled, with a bootstrap
   over events and seeds. Events with large water bodies dominate here.
3. Cost of an unseen event, without filtering. The official test chips of each event, scored by
   models trained with that event (results/runs) and without it (results/loeo), same seeds.

Usage (from the project root):
    python scripts/analyze_loeo.py
Output: results/analysis/loeo_events.csv, results/analysis/loeo_summary.csv, tables in the terminal.
"""

import csv
import itertools
from pathlib import Path

import numpy as np
from scipy import stats

from analyze import REGIONS, ci, iou, write_csv
from event_bootstrap import draw_weights, holm, resampled_iou

EVENTS = ["Bolivia", "Ghana", "India", "Mekong", "Nigeria", "Pakistan", "Paraguay", "Somalia",
          "Spain", "Sri-Lanka", "USA"]
FILTERS = ["lee5", "gaussian5"]
SEEDS = [0, 1, 2]


def read_counts(path, event, split=None):
    """{region: {chip: [TP, FP, FN, TN]}} for the chips of one event."""
    out = {region: {} for region in REGIONS}
    for r in csv.DictReader(open(path)):
        if r["chip_id"].rsplit("_", 1)[0] == event and split in (None, r["split"]):
            out[r["region"]][r["chip_id"]] = [int(r[k]) for k in ("tp", "fp", "fn", "tn")]
    return out


def load(event, condition, split=None, trained_with_event=False):
    """{region: array (seeds, chips, 4)}, chips in alphabetical order."""
    from_main = trained_with_event or event == "Bolivia"
    per_seed = []
    for seed in SEEDS:
        name = f"runs/{condition}_seed{seed}" if from_main else f"loeo/{event}_{condition}_seed{seed}"
        path = Path("results") / name / "per_chip.csv"
        if not path.exists():
            raise SystemExit(f"Missing: {path}. Finish the training first (scripts/run_loeo.sh).")
        per_seed.append(read_counts(path, event, split))
    chips = sorted(per_seed[0]["all"])
    assert all(sorted(p["all"]) == chips for p in per_seed)
    return {region: np.array([[p[region][c] for c in chips] for p in per_seed]) for region in REGIONS}


def sign_flip_p(d):
    """Exact two-sided test: how often random signs give a mean at least as far from 0."""
    signs = np.array(list(itertools.product([1, -1], repeat=len(d))))
    return float((np.abs(signs @ d) >= abs(d.sum()) - 1e-12).mean())


def main():
    data = {(e, c): load(e, c) for e in EVENTS for c in ["none"] + FILTERS}

    rows = []
    for e in EVENTS:
        none = data[(e, "none")]
        row = {"event": e, "n_chips": none["all"].shape[1]}
        for region in REGIONS:
            base = iou(none[region].sum(axis=1))
            row[f"none_{region}"] = round(float(base.mean()), 4)
            for c in FILTERS:
                diff = iou(data[(e, c)][region].sum(axis=1)) - base
                row[f"{c}_{region}"] = float(diff.mean())
                row[f"{c}_{region}_seeds_lower"] = int((diff < 0).sum())
        if e != "Bolivia":
            seen = load(e, "none", split="test", trained_with_event=True)["all"]
            unseen = load(e, "none", split="test")["all"]
            assert seen.shape == unseen.shape
            row["test_chips"] = seen.shape[1]
            row["seen"] = round(float(iou(seen.sum(axis=1)).mean()), 4)
            row["unseen"] = round(float(iou(unseen.sum(axis=1)).mean()), 4)
        else:
            row["test_chips"], row["seen"], row["unseen"] = "", "", ""
        rows.append(row)

    summary, p_values = [], []
    groups = np.concatenate([[e] * data[(e, "none")]["all"].shape[1] for e in EVENTS])
    weights = draw_weights(groups)
    for region in REGIONS:
        pooled = {c: np.concatenate([data[(e, c)][region] for e in EVENTS], axis=1) for c in ["none"] + FILTERS}
        none_samples = resampled_iou(pooled["none"], weights)
        for c in FILTERS:
            d = np.array([r[f"{c}_{region}"] for r in rows])
            half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            p_values.append(sign_flip_p(d))
            lo, hi = ci(resampled_iou(pooled[c], weights) - none_samples)
            point = iou(pooled[c].sum(axis=1)).mean() - iou(pooled["none"].sum(axis=1)).mean()
            summary.append({"region": region, "condition": c, "mean_diff": round(d.mean(), 4),
                            "low": round(d.mean() - half, 4), "high": round(d.mean() + half, 4),
                            "median_diff": round(float(np.median(d)), 4), "events_lower": int((d < 0).sum()),
                            "pooled_diff": round(float(point), 4),
                            "pooled_low": round(lo, 4), "pooled_high": round(hi, 4)})
    for r, p, adjusted in zip(summary, p_values, holm(p_values)):
        r["p"], r["p_holm"] = round(p, 4), round(float(adjusted), 4)
    for r in rows:
        for key in [k for k in r if k.startswith(tuple(FILTERS)) and not k.endswith("lower")]:
            r[key] = round(r[key], 4)
    write_csv("loeo_events.csv", rows)
    write_csv("loeo_summary.csv", summary)

    print("IoU on each held-out event; change with each filter (seeds out of 3 where it is lower)")
    print(f"{'event':10s} {'chips':>5s} {'none':>6s} {'lee5':>11s} {'gaussian5':>11s}"
          f" | {'edge none':>9s} {'lee5':>11s} {'gaussian5':>11s}")
    for r in rows:
        cell = lambda c, g: f"{r[f'{c}_{g}']:+8.3f} ({r[f'{c}_{g}_seeds_lower']})"
        print(f"{r['event']:10s} {r['n_chips']:5d} {r['none_all']:6.3f} {cell('lee5', 'all')} {cell('gaussian5', 'all')}"
              f" | {r['none_edge']:9.3f} {cell('lee5', 'edge')} {cell('gaussian5', 'edge')}")

    print("\nMean over the 11 events (each event counts the same)")
    print(f"{'region':9s} {'filter':10s} {'mean':>7s} {'95% interval':>18s} {'lower in':>9s} {'p':>7s} {'p_holm':>7s}"
          f" | {'pooled':>7s} {'95% interval':>18s}")
    for r in summary:
        print(f"{r['region']:9s} {r['condition']:10s} {r['mean_diff']:+7.3f} [{r['low']:+.4f}, {r['high']:+.4f}]"
              f" {r['events_lower']:4d}/11   {r['p']:7.4f} {r['p_holm']:7.4f}"
              f" | {r['pooled_diff']:+7.3f} [{r['pooled_low']:+.4f}, {r['pooled_high']:+.4f}]")

    print("\nCost of an unseen event (no filter, official test chips only)")
    print(f"{'event':10s} {'chips':>5s} {'seen':>6s} {'unseen':>7s} {'change':>7s}")
    changes = []
    for r in rows:
        if r["seen"] != "":
            changes.append(r["unseen"] - r["seen"])
            print(f"{r['event']:10s} {r['test_chips']:5d} {r['seen']:6.3f} {r['unseen']:7.3f} {changes[-1]:+7.3f}")
    changes = np.array(changes)
    half = stats.t.ppf(0.975, len(changes) - 1) * changes.std(ddof=1) / np.sqrt(len(changes))
    print(f"Mean change over {len(changes)} events: {changes.mean():+.3f}"
          f" [{changes.mean() - half:+.3f}, {changes.mean() + half:+.3f}], p = {sign_flip_p(changes):.4f}")


if __name__ == "__main__":
    main()