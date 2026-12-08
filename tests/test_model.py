"""Tests for the U-Net and the loss."""

import torch

from floodseg.losses import ce_dice_loss, dice_loss
from floodseg.model import UNet


def test_unet_output_shape():
    model = UNet()
    out = model(torch.randn(2, 2, 64, 64))
    assert out.shape == (2, 2, 64, 64)


def test_unet_size():
    n = sum(p.numel() for p in UNet().parameters())
    assert 1_500_000 < n < 2_500_000      # about 1.9 million parameters with base=16


def test_dice_loss_perfect_and_wrong():
    target = torch.tensor([[[1, 0], [0, -1]]])
    perfect = torch.tensor([[[[-9.0, 9.0], [9.0, 0.0]], [[9.0, -9.0], [-9.0, 0.0]]]])  # class 1 only at (0,0)
    wrong = -perfect
    assert dice_loss(perfect, target) < 0.01
    assert dice_loss(wrong, target) > 0.5


def test_loss_ignores_minus_one_and_backpropagates():
    logits = torch.randn(1, 2, 8, 8, requires_grad=True)
    target = torch.full((1, 8, 8), -1)
    assert ce_dice_loss(logits, target).item() == 0.0     # nothing valid
    target[0, :4] = 1
    target[0, 4:] = 0
    loss = ce_dice_loss(logits, target)
    loss.backward()
    assert torch.isfinite(loss) and logits.grad.abs().sum() > 0