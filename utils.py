"""Shared tensor/image conversion utilities for SA-RFM and comparison methods."""

import numpy as np
import torch


def to_var(x, volatile=False):
    """Convert numpy array or torch tensor to float32 torch.Tensor."""
    del volatile
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x)
    if isinstance(x, torch.Tensor):
        x = x.float()
    return x


def four2three(img):
    """Explicitly convert (1, C, H, W) or (C, H, W) numpy array to (H, W, C)."""
    img = np.squeeze(img)
    if img.ndim == 3:
        img = np.transpose(img, (1, 2, 0))
    return img


def three2four(img):
    """Explicitly convert (H, W, C) numpy array to (1, C, H, W)."""
    img = np.transpose(img, (2, 0, 1))
    return np.expand_dims(img, axis=0)
