"""Stage 2: Extract digits from a highlighted receipt patch and classify via CART + Hu moments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from skimage import exposure, filters, measure, morphology, transform

from receipt_reader.classifier import DigitClassifier
from receipt_reader.image_utils import color_distance, disk_footprint, mark_colored_pixels


@dataclass(frozen=True)
class DetectedSymbol:
    """A single connected component classified from the binarized highlight region."""

    label: str
    confidence: float
    bbox: tuple[int, int, int, int]
    area: int
    centroid: tuple[float, float]
    average_rgb: tuple[float, float, float]


@dataclass(frozen=True)
class HighlightResult:
    """Outputs of Stage 2 highlight cropping, binarization, and symbol classification."""

    source_image: np.ndarray
    highlight_mask: np.ndarray
    cropped_highlight: np.ndarray
    erased_colors: np.ndarray
    binary_mask: np.ndarray
    symbols: list[DetectedSymbol]


def erase_highlighter_colors(image: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    """Suppress bright neon highlighter ink by taking max(R, G, B) / 255.

    Highlighter inks stay bright in at least one RGB channel, whereas dark printed
    receipt ink has low values across all three channels.
    """
    result = np.ones(image.shape[:2], dtype=np.float64)
    mask = color_distance(image) >= threshold
    result[mask] = image.max(axis=2)[mask] / 255.0
    return result


def average_rgb(image: np.ndarray) -> tuple[float, float, float]:
    """Return the mean (R, G, B) color of an RGB patch."""
    if image.size == 0:
        return (0.0, 0.0, 0.0)
    means = image.reshape(-1, image.shape[-1]).mean(axis=0)
    return (float(means[0]), float(means[1]), float(means[2]))


def _sort_reading_order(symbols: list[DetectedSymbol]) -> list[DetectedSymbol]:
    """Sort symbols roughly top-to-bottom by text line, then left-to-right."""
    if not symbols:
        return []
    heights = [s.bbox[2] - s.bbox[0] for s in symbols]
    line_tol = max(8.0, float(np.median(heights)) * 0.6)

    sorted_by_y = sorted(symbols, key=lambda s: s.centroid[0])
    lines: list[list[DetectedSymbol]] = []
    for sym in sorted_by_y:
        if not lines:
            lines.append([sym])
            continue
        prev_y = float(np.mean([s.centroid[0] for s in lines[-1]]))
        if abs(sym.centroid[0] - prev_y) <= line_tol:
            lines[-1].append(sym)
        else:
            lines.append([sym])

    ordered: list[DetectedSymbol] = []
    for line in lines:
        ordered.extend(sorted(line, key=lambda s: s.centroid[1]))
    return ordered


class HighlightReader:
    """Segments a highlighted area on a receipt and classifies printed digits."""

    def __init__(
        self,
        classifier: DigitClassifier | None = None,
        color_threshold: float = 0.25,
        percentiles: tuple[float, float] = (10.0, 40.0),
        opening_radius: int = 2,
        max_short_side: int = 700,
        min_symbol_area: int = 12,
        include_non_digits: bool = False,
    ) -> None:
        self.classifier = classifier or DigitClassifier()
        self.color_threshold = color_threshold
        self.percentiles = percentiles
        self.opening_radius = opening_radius
        self.max_short_side = max_short_side
        self.min_symbol_area = min_symbol_area
        self.include_non_digits = include_non_digits

    def _prepare_image(self, image: np.ndarray) -> np.ndarray:
        short_side = min(image.shape[0], image.shape[1])
        if short_side <= self.max_short_side:
            return image.copy()
        scale = self.max_short_side / short_side
        rescaled = transform.rescale(
            image, (scale, scale, 1.0), anti_aliasing=True, preserve_range=True
        )
        return np.clip(np.round(rescaled), 0, 255).astype(np.uint8)

    def _find_highlight_mask(self, image: np.ndarray) -> np.ndarray:
        short_side = min(image.shape[0], image.shape[1])
        seed = (short_side**2) / 10000.0
        radius = seed if seed < 50.0 else seed / 2.5

        mask = mark_colored_pixels(image, threshold=self.color_threshold)
        footprint = disk_footprint(radius)
        closed = morphology.closing(mask, footprint)
        opened = morphology.opening(closed, footprint)
        mask = opened if np.any(opened) else closed
        if not np.any(mask):
            raise ValueError("No colored highlight region detected in image.")

        mask = morphology.convex_hull_object(mask, connectivity=2)
        return morphology.convex_hull_image(mask)

    def process(self, image: np.ndarray) -> HighlightResult:
        """Run Stage 2 highlight cropping, color removal, Otsu binarization, and CART recognition."""
        prepared = self._prepare_image(image)
        highlight_mask = self._find_highlight_mask(prepared)

        labeled = measure.label(highlight_mask, connectivity=2)
        regions = measure.regionprops(labeled)
        if not regions:
            raise ValueError("No connected highlight region found.")

        largest = max(regions, key=lambda r: r.area)
        r0, c0, r1, c1 = largest.bbox
        cropped = prepared[r0:r1, c0:c1]

        erased = erase_highlighter_colors(cropped, threshold=0.0)
        p_low, p_high = np.percentile(erased, self.percentiles)
        if p_high > p_low:
            rescaled = exposure.rescale_intensity(erased, in_range=(p_low, p_high))
        else:
            rescaled = erased

        otsu_threshold = filters.threshold_otsu(rescaled)
        binary_mask = rescaled > otsu_threshold
        effective_opening = (
            self.opening_radius if min(cropped.shape[:2]) >= 150 else min(self.opening_radius, 1)
        )
        if effective_opening > 0:
            binary_mask = morphology.opening(binary_mask, disk_footprint(effective_opening))

        symbols = self._classify_regions(cropped, binary_mask)

        return HighlightResult(
            source_image=prepared,
            highlight_mask=highlight_mask,
            cropped_highlight=cropped,
            erased_colors=erased,
            binary_mask=binary_mask,
            symbols=symbols,
        )

    def _classify_regions(
        self,
        cropped_rgb: np.ndarray,
        binary_mask: np.ndarray,
    ) -> list[DetectedSymbol]:
        foreground = ~binary_mask
        labeled = measure.label(foreground, background=0, connectivity=1)
        regions = measure.regionprops(labeled)

        symbols: list[DetectedSymbol] = []
        for region in regions:
            if region.area < self.min_symbol_area:
                continue

            label, confidence = self.classifier.predict_with_confidence(region.moments_hu)
            if not self.include_non_digits and label in ("stain", "comma"):
                continue

            r0, c0, r1, c1 = region.bbox
            patch = cropped_rgb[r0:r1, c0:c1]
            symbols.append(
                DetectedSymbol(
                    label=label,
                    confidence=confidence,
                    bbox=(int(r0), int(c0), int(r1), int(c1)),
                    area=int(region.area),
                    centroid=(float(region.centroid[0]), float(region.centroid[1])),
                    average_rgb=average_rgb(patch),
                )
            )

        return _sort_reading_order(symbols)
