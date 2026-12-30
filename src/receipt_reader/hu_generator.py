"""Extract Hu invariant moments from labeled digit/comma/stain example images."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from skimage import io, measure

DEFAULT_LABELS: tuple[str, ...] = (
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "comma",
    "stain",
)


def load_grayscale(path: str | Path) -> np.ndarray:
    """Load an image as a float64 grayscale array in [0, 1]."""
    return np.asarray(io.imread(str(path), as_gray=True), dtype=np.float64)


def trim(image: np.ndarray, threshold: float = 0.4) -> np.ndarray:
    """Crop an image tightly to the bounding box of pixels darker than threshold."""
    foreground = image < threshold
    if not np.any(foreground):
        raise ValueError(f"No pixels below threshold {threshold} found in image.")

    rows = np.where(np.any(foreground, axis=1))[0]
    cols = np.where(np.any(foreground, axis=0))[0]
    return image[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]


def compute_hu_moments(image: np.ndarray) -> np.ndarray:
    """Compute the 7 scale- and rotation-invariant Hu moments for a foreground image."""
    moments = measure.moments(image)
    area = moments[0, 0]
    if area == 0:
        return np.zeros(7, dtype=np.float64)

    center_row = moments[1, 0] / area
    center_col = moments[0, 1] / area
    central = measure.moments_central(image, center=(center_row, center_col))
    normalized = measure.moments_normalized(central)
    return np.asarray(measure.moments_hu(normalized), dtype=np.float64)


def extract_dataset(
    directory: str | Path,
    labels: tuple[str, ...] = DEFAULT_LABELS,
    threshold: float = 0.4,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Hu moment feature vectors and labels for all training crops in directory."""
    root = Path(directory)
    features: list[np.ndarray] = []
    targets: list[str] = []

    for label in labels:
        matches = sorted(
            root.glob(f"{label}_*.jpg"),
            key=lambda p: int(p.stem.rsplit("_", 1)[1]) if p.stem.rsplit("_", 1)[1].isdigit() else 0,
        )
        for image_path in matches:
            gray = load_grayscale(image_path)
            cropped = trim(gray, threshold=threshold)
            hu = compute_hu_moments(1.0 - cropped)
            features.append(hu)
            targets.append(label)

    if not features:
        raise FileNotFoundError(f"No labeled training images found in {root}")

    return np.vstack(features), np.asarray(targets, dtype=str)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Hu moment feature vectors from labeled digit crop images."
    )
    parser.add_argument(
        "directory",
        nargs="?",
        default="assets/training_digits",
        help="Directory containing <label>_<index>.jpg files.",
    )
    args = parser.parse_args()

    features, labels = extract_dataset(args.directory)
    print(f"Extracted {len(labels)} samples across {len(set(labels))} classes:")
    for row, label in zip(features, labels):
        values = ", ".join(f"{v:.12g}" for v in row)
        print(f"    ({values}, {str(label)!r}),")


if __name__ == "__main__":
    main()
