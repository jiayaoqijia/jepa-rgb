"""Shared RGB preprocessing for training and control. No simulator imports."""

import numpy as np


def patches(rgb):
    """Four 40x40 patches on the calibrated goal row, area-pooled to 5x5."""
    if rgb.shape != (240, 320, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected a 240x320 RGB camera frame")
    # The table dominates each frame. Undo global illumination and color cast.
    white = np.maximum(np.median(rgb[::4, ::4], axis=(0, 1)), 1)
    strip = rgb[192:232, 80:240].astype(np.float32)
    small = strip.reshape(5, 8, 4, 5, 8, 3).mean((1, 4)).transpose(1, 0, 2, 3)
    return (small / white - 1).astype(np.float32).reshape(4, 75)
