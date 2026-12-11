# Does SAR Speckle Filtering Improve Flood Segmentation?

A controlled evaluation of accuracy and cross-event generalization using Sen1Floods11.

Final research project – Digital Image Processing, Dakar American University of Science and Technology (DAUST).
Author: Daro Dieng SARR

## Main result

Classical speckle filtering helps simple threshold methods but brings no benefit to a U-Net.

| Method | Effect of filtering (test split, water IoU) |
| --- | --- |
| Otsu threshold (VV) | 0.321 → 0.435 with Lee 7×7 (+0.114) |
| U-Net | No filter improves it; best score without filtering (0.666). Lee 7×7: −0.011 (significant) |
| U-Net, pixels within 3 px of water boundaries | −0.021 to −0.026 for Lee 5×5, median and Gaussian (significant) |
| U-Net, unseen Bolivia event | No significant effect of any filter |

## Research questions

1. Does classical speckle filtering improve U-Net flood segmentation on flood events seen during training?
2. Does any effect persist on an unseen flood event (Bolivia)?
3. Where does filtering help or hurt: near water boundaries or inside water bodies?

## Method in short

- **Data:** Sen1Floods11 v1.1 hand-labeled subset (Bonafilia et al., 2020): 446 Sentinel-1 chips (512 × 512 px, 10 m, VV and VH in dB) from 11 flood events. Official splits: train 252, validation 89, test 90, Bolivia 15 (held-out event).
- **7 conditions:** no filter; Lee 3×3, 5×5, 7×7; median 5×5; Gaussian 5×5; bilateral 5×5.
- **Image-quality measures:** ENL of water interior, land/water separability, edge contrast.
- **Threshold baselines:** Otsu and a supervised threshold, fitted on the training split only.
- **U-Net:** 1.94 M parameters, cross-entropy + Dice loss, 50 epochs with a cosine learning-rate schedule, 5 seeds per condition (35 models).
- **Evaluation:** pooled water IoU, F1, precision, recall; all / edge / interior pixels; paired bootstrap 95% confidence intervals over chips and seeds.

## Setup (macOS)

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    pip install -e .

The data download needs the Google Cloud SDK (`brew install --cask google-cloud-sdk`) for `gsutil`.

## Reproduce the results

Run from the project root, in this order:

| Step | Command | What it does | Time (MacBook Pro M4) |
| --- | --- | --- | --- |
| 1 | `bash scripts/download_data.sh` | Downloads S1Hand, LabelHand and the official splits | a few minutes |
| 2 | `python scripts/check_data.py` | Checks splits, missing pixels, label and value statistics | < 1 min |
| 3 | `python scripts/make_filtered.py` | Writes filtered chips for all 7 conditions and their statistics | ~5 min |
| 4 | `python scripts/measure_quality.py` | Image-quality measures → `results/quality.csv` | ~2 min |
| 5 | `python scripts/run_threshold.py` | Otsu and supervised thresholds → `results/threshold.csv` | ~2 min |
| 6 | `caffeinate -i bash scripts/run_all.sh` | Trains the 35 U-Nets → `results/runs/` | ~7 h |
| 7 | `python scripts/aggregate.py` | Mean ± std over seeds → `results/runs/summary.csv` | seconds |
| 8 | `python scripts/evaluate.py` | Per-chip counts for all models and thresholds | ~2 min |
| 9 | `python scripts/analyze.py` | Bootstrap confidence intervals → `results/analysis/` | seconds |
| 10 | `python scripts/make_figures.py` | Paper figures → `results/figures/` | < 1 min |

Helper scripts: `scripts/inspect_chip.py <chip_id>` shows one chip; `scripts/compare_filters.py <chip_id> [window]` compares all filters on one chip.

Trained model weights (`best.pt`) are not stored in the repository (see `.gitignore`); step 6 recreates them.

## Live demo

    streamlit run app.py

Opens in the browser with three modes: segmentation (choose a chip, a filter condition and a seed; see U-Net and Otsu predictions with their scores), filter playground (any filter and window size), and new image (upload a VV/VH GeoTIFF in dB). Requires the trained models from step 6.

## Tests

    pytest

Tests cover data loading, filters, image-quality measures, metrics and thresholds, the U-Net and loss, and the demo's preprocessing.

## Project structure

    app.py              live demo (Streamlit)
    src/floodseg/       library code
        data.py         dataset, splits, normalisation statistics
        filters.py      Lee, median, Gaussian, bilateral filters and the 7 conditions
        quality.py      ENL, separability, edge contrast
        threshold.py    Otsu and supervised thresholds
        metrics.py      IoU, F1, precision, recall
        model.py        U-Net
        losses.py       cross-entropy + Dice loss
        utils.py        seeds and device selection
        demo.py         helpers for the demo
    scripts/            steps of the pipeline (see the table above)
    tests/              automatic tests
    results/            all results: statistics, CSV files, runs, logs, analysis, figures
        runs_v1/        pilot experiment (early stopping), kept for transparency
    data/               dataset and filtered chips (not tracked by git)

## Reference

D. Bonafilia, B. Tellman, T. Anderson, and E. Issenberg, "Sen1Floods11: A georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1," CVPR Workshops, 2020.