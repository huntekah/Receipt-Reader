"""Shared low-level image utilities for receipt and highlight processing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from skimage import io, morphology


def load_rgb_image(path: str | Path) -> np.ndarray:
    """Load an image as an 8-bit RGB NumPy array of shape (H, W, 3)."""
    image = io.imread(str(path))
    if image.ndim == 2:
        image = np.stack([image, image, image], axis=-1)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = image[:, :, :3]

    if image.dtype != np.uint8:
        if np.issubdtype(image.dtype, np.floating) and image.max() <= 1.0:
            image = np.clip(np.round(image * 255.0), 0, 255).astype(np.uint8)
        else:
            image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def color_distance(image: np.ndarray) -> np.ndarray:
    """Compute per-pixel normalized L1 distance from grayscale mean (range ~0..1.33)."""
    rgb = image.astype(np.float64)
    grey = rgb.mean(axis=2, keepdims=True)
    return np.abs(rgb - grey).sum(axis=2) / 255.0


def mark_colored_pixels(image: np.ndarray, threshold: float = 0.25) -> np.ndarray:
    """Return a boolean mask of pixels whose color saturation exceeds threshold."""
    return color_distance(image) > threshold


def apply_mask(image: np.ndarray, mask: np.ndarray, background: int = 255) -> np.ndarray:
    """Return a copy of an RGB image with pixels outside mask replaced by background."""
    result = np.full_like(image, fill_value=background)
    result[mask.astype(bool)] = image[mask.astype(bool)]
    return result


def disk_footprint(radius: float):
    """Return a morphological disk footprint with a safe positive integer radius.

    Uses scikit-image's sequence decomposition for larger radii so morphological
    operations run orders of magnitude faster on high-resolution images.
    """
    r = max(1, int(round(radius)))
    if r > 4:
        return morphology.disk(r, decomposition="sequence")
    return morphology.disk(r)


def rgb_to_hex(rgb: tuple[float, float, float]) -> str:
    """Convert an RGB triplet in 0..255 (or 0..1 floats) to a #rrggbb hex string."""
    r, g, b = rgb
    if max(r, g, b) <= 1.0 and all(isinstance(v, float) for v in (r, g, b)):
        r, g, b = r * 255.0, g * 255.0, b * 255.0
    ri = int(max(0, min(255, round(r))))
    gi = int(max(0, min(255, round(g))))
    bi = int(max(0, min(255, round(b))))
    return f"#{ri:02x}{gi:02x}{bi:02x}"
