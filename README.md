# Does SAR Speckle Filtering Improve Flood Segmentation?

A controlled evaluation of accuracy and cross-event generalization using Sen1Floods11.

Final research project – Digital Image Processing, Dakar American University of Science and Technology (DAUST).

## Research question

Do classical speckle filters (Lee, median, Gaussian, bilateral) improve U-Net flood
segmentation on Sentinel-1 SAR imagery, and do any improvements hold on flood events
not seen during training?

## Data

Sen1Floods11 v1.1, hand-labeled subset (Bonafilia et al., 2020): Sentinel-1 SAR chips
(VV and VH) with water / not-water labels from 11 flood events.
The dataset is not stored in this repository.

## Setup (macOS)

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Project structure

    src/        main code (data loading, filters, model, metrics)
    scripts/    programs run from the terminal (download, train, evaluate)
    tests/      automatic tests
    notebooks/  exploration and live demo
    results/    metrics and figures
    data/       dataset (not tracked by git)

## Status

- [x] Project structure and environment
- [ ] Data download and checks
- [ ] Data loader
- [ ] Speckle filters
- [ ] Otsu baseline
- [ ] U-Net experiments
- [ ] Evaluation and failure analysis
- [ ] Live demo notebook