"""Tests for the data loader on the real dataset. Run from the project root: pytest"""

import numpy as np
import pytest
import rasterio
import torch

from floodseg.data import IGNORE_INDEX, S1_DIR, STATS_DIR, Sen1Floods11, s1_dir_for

pytestmark = pytest.mark.skipif(not (STATS_DIR / "none.json").exists(),
                                reason="run scripts/make_filtered.py first")


def test_split_sizes():
    sizes = [len(Sen1Floods11(s)) for s in ["train", "valid", "test", "bolivia"]]
    assert sizes == [252, 89, 90, 15]


def test_item_shapes_and_values():
    item = Sen1Floods11("train")[0]
    assert item["image"].shape == (2, 512, 512)
    assert item["image"].dtype == torch.float32
    assert item["label"].shape == (512, 512)
    assert torch.isfinite(item["image"]).all()
    assert set(item["label"].unique().tolist()) <= {-1, 0, 1}


def test_missing_pixels_are_ignored():
    ds = Sen1Floods11("train")
    for i, chip_id in enumerate(ds.chip_ids):
        with rasterio.open(S1_DIR / f"{chip_id}_S1Hand.tif") as src:
            missing = ~np.isfinite(src.read()).all(axis=0)
        if missing.any():
            item = ds[i]
            missing = torch.from_numpy(missing)
            assert (item["label"][missing] == IGNORE_INDEX).all()
            assert (item["image"][:, missing] == 0).all()
            return
    pytest.fail("no chip with missing pixels found in train")


def test_augmentation_moves_image_and_label_together():
    plain = Sen1Floods11("train")[0]
    augmented_ds = Sen1Floods11("train", augment=True)
    torch.manual_seed(0)
    for _ in range(10):
        aug = augmented_ds[0]
        matched = False
        # every flip/rotation combination = optional left-right flip, then k rotations
        for flip in (False, True):
            for k in range(4):
                image, label = plain["image"], plain["label"]
                if flip:
                    image, label = image.flip(-1), label.flip(-1)
                image, label = torch.rot90(image, k, (-2, -1)), torch.rot90(label, k, (-2, -1))
                if torch.equal(image, aug["image"]):
                    assert torch.equal(label, aug["label"])
                    matched = True
        assert matched

def test_filtered_condition_loads():
    if not (STATS_DIR / "lee5.json").exists():
        pytest.skip("lee5 not generated")
    ds = Sen1Floods11("bolivia", condition="lee5")
    assert ds.s1_dir == s1_dir_for("lee5")
    item = ds[0]
    assert item["image"].shape == (2, 512, 512) and torch.isfinite(item["image"]).all() 

def test_random_crop():
    item = Sen1Floods11("train", crop=256)[0]
    assert item["image"].shape == (2, 256, 256)
    assert item["label"].shape == (256, 256)           