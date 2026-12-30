"""Stage 1: Isolate the receipt paper and colored highlighter zones from a full photo."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from skimage import measure, morphology

from receipt_reader.image_utils import apply_mask, disk_footprint, mark_colored_pixels


@dataclass(frozen=True)
class ReceiptCropResult:
    """Outputs of Stage 1 receipt and highlight isolation."""

    original: np.ndarray
    receipt_mask: np.ndarray
    highlight_mask: np.ndarray
    isolated_image: np.ndarray


class ReceiptCropper:
    """Detects white receipt paper and isolates highlighter-marked regions."""

    def __init__(
        self,
        white_threshold: float = 0.3,
        color_threshold: float = 0.25,
    ) -> None:
        self.white_threshold = white_threshold
        self.color_threshold = color_threshold

    def mark_white_paper(self, image: np.ndarray) -> np.ndarray:
        """Mark bright pixels likely belonging to the receipt paper."""
        return (image.min(axis=2) / 255.0) > self.white_threshold

    def process(self, image: np.ndarray) -> ReceiptCropResult:
        """Run Stage 1 receipt paper detection and highlight region isolation."""
        height = image.shape[0]

        paper_mask = self.mark_white_paper(image)
        paper_mask = morphology.opening(paper_mask, disk_footprint(height / 100.0))
        paper_mask = morphology.closing(paper_mask, disk_footprint(height / 35.0))
        paper_mask = ndi.binary_fill_holes(paper_mask)

        if np.any(paper_mask):
            labeled = measure.label(paper_mask, connectivity=2)
            largest = max(measure.regionprops(labeled), key=lambda r: r.area)
            receipt_mask = morphology.erosion(labeled == largest.label, disk_footprint(3))
            if not np.any(receipt_mask):
                receipt_mask = labeled == largest.label
        else:
            receipt_mask = np.ones(image.shape[:2], dtype=bool)
        receipt_only = apply_mask(image, receipt_mask, background=255)

        color_mask = mark_colored_pixels(receipt_only, threshold=self.color_threshold)
        highlight_mask = morphology.closing(color_mask, disk_footprint(height / 35.0))
        isolated = apply_mask(receipt_only, highlight_mask, background=255)

        return ReceiptCropResult(
            original=image,
            receipt_mask=receipt_mask,
            highlight_mask=highlight_mask,
            isolated_image=isolated,
        )
