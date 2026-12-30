"""Unit and smoke tests for the Receipt Reader pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from numpy import testing

from receipt_reader import DigitClassifier, HighlightReader, ReceiptCropper
from receipt_reader.cli import main as cli_main
from receipt_reader.hu_generator import compute_hu_moments, extract_dataset, trim
from receipt_reader.image_utils import load_rgb_image, mark_colored_pixels, rgb_to_hex

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets"


def test_trim_keeps_tight_bounding_box() -> None:
    """Preserves the original TDD_tests cases for digit crop trimming."""
    array = np.array(
        [
            [0, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 0],
        ]
    )
    testing.assert_array_equal(trim(array), array)

    array = np.array(
        [
            [1, 1, 1, 1],
            [1, 1, 0, 0],
            [1, 0, 1, 0],
            [1, 0, 0, 1],
        ]
    )
    testing.assert_array_equal(
        trim(array),
        np.array(
            [
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
            ]
        ),
    )

    array = np.array(
        [
            [1, 1, 1, 1],
            [1, 1, 0, 1],
            [1, 0, 0, 1],
            [1, 1, 1, 1],
        ]
    )
    testing.assert_array_equal(
        trim(array),
        np.array(
            [
                [1, 0],
                [0, 0],
            ]
        ),
    )


def test_trim_raises_when_no_foreground() -> None:
    with pytest.raises(ValueError, match="No pixels below threshold"):
        trim(np.ones((4, 4), dtype=np.float64), threshold=0.4)


def test_rgb_to_hex() -> None:
    assert rgb_to_hex((255, 0, 128)) == "#ff0080"
    assert rgb_to_hex((0.0, 1.0, 0.0)) == "#00ff00"


def test_mark_colored_pixels_distinguishes_highlight_from_gray() -> None:
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    image[0, 0] = [240, 240, 240]  # white paper
    image[0, 1] = [30, 30, 30]  # dark printed ink
    image[1, 0] = [50, 220, 240]  # cyan highlighter
    image[1, 1] = [245, 240, 40]  # yellow highlighter

    mask = mark_colored_pixels(image, threshold=0.25)
    testing.assert_array_equal(mask, np.array([[False, False], [True, True]]))


def test_classifier_predicts_bundled_training_samples() -> None:
    clf = DigitClassifier(max_depth=9)
    sample = np.array(
        [
            0.382355178934,
            0.105505336923,
            0.000402779526671,
            9.77116559713e-05,
            1.37075172973e-08,
            1.42261810207e-05,
            1.37062202924e-08,
        ]
    )
    label, confidence = clf.predict_with_confidence(sample)
    assert label == "stain"
    assert 0.0 < confidence <= 1.0


def test_hu_generator_matches_training_digits_directory() -> None:
    features, labels = extract_dataset(ASSETS_DIR / "training_digits")
    assert features.shape == (len(labels), 7)
    assert len(labels) >= 200
    assert set(labels) >= {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "comma", "stain"}
    assert np.all(np.isfinite(features))


def test_compute_hu_moments_handles_empty_image() -> None:
    hu = compute_hu_moments(np.zeros((10, 10), dtype=np.float64))
    testing.assert_array_equal(hu, np.zeros(7, dtype=np.float64))


def test_highlight_reader_on_sample_crop() -> None:
    image = load_rgb_image(ASSETS_DIR / "highlights" / "plamka_01.jpg")
    result = HighlightReader().process(image)
    assert result.cropped_highlight.size > 0
    assert result.binary_mask.dtype == np.bool_
    assert len(result.symbols) >= 10
    assert all(sym.label.isdigit() for sym in result.symbols)


def test_full_receipt_pipeline_and_cli_save(tmp_path: Path) -> None:
    receipt_path = ASSETS_DIR / "receipts" / "receipt_01.jpg"
    image = load_rgb_image(receipt_path)
    crop = ReceiptCropper().process(image)
    result = HighlightReader().process(crop.isolated_image)
    assert len(result.symbols) >= 1

    out_png = tmp_path / "receipt_01_out.png"
    exit_code = cli_main([str(receipt_path), "--save", str(out_png), "--no-show"])
    assert exit_code == 0
    assert out_png.exists() and out_png.stat().st_size > 0
