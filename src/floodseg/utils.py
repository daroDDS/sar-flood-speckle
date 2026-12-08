"""Reproducibility and device helpers."""

import random

import numpy as np
import torch


def set_seed(seed):
    """Fix the random number generators of Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    """Apple GPU (MPS) on a Mac, CUDA GPU if available, otherwise CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")