"""Training loss: cross-entropy + Dice, both ignoring pixels labelled -1.

Cross-entropy scores every pixel separately. Dice scores the overlap of the whole
predicted water area with the true water area, so the rare water class (about 8% of
pixels) cannot be ignored by the model.
"""

import torch
import torch.nn.functional as F

IGNORE_INDEX = -1


def dice_loss(logits, target, eps=1.0):
    """1 - Dice of the predicted water probability, on valid pixels."""
    valid = target != IGNORE_INDEX
    prob_water = logits.softmax(dim=1)[:, 1][valid]
    is_water = (target[valid] == 1).float()
    intersection = (prob_water * is_water).sum()
    return 1 - (2 * intersection + eps) / (prob_water.sum() + is_water.sum() + eps)


def ce_dice_loss(logits, target):
    if not (target != IGNORE_INDEX).any():  # a batch with no valid pixel: nothing to learn
        return logits.sum() * 0.0
    return F.cross_entropy(logits, target, ignore_index=IGNORE_INDEX) + dice_loss(logits, target)