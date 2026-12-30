"""Command-line interface for Receipt Reader."""

from __future__ import annotations

import argparse
from pathlib import Path

from receipt_reader.classifier import DigitClassifier
from receipt_reader.highlight_reader import HighlightReader
from receipt_reader.image_utils import load_rgb_image, rgb_to_hex
from receipt_reader.receipt_cropper import ReceiptCropper
from receipt_reader.visualize import render_pipeline_figure


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="receipt-reader",
        description="Isolate highlighter-marked prices on receipts and classify digits using Hu moments + CART.",
    )
    parser.add_argument(
        "image",
        type=Path,
        help="Path to a receipt photo or cropped highlight image.",
    )
    parser.add_argument(
        "--mode",
        choices=("receipt", "highlight"),
        default="receipt",
        help="Use 'receipt' for full receipt photos (Stage 1 + 2) or 'highlight' for pre-cropped patches (Stage 2 only).",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=9,
        help="Maximum depth of the CART decision tree classifier (default: 9).",
    )
    parser.add_argument(
        "--include-all",
        action="store_true",
        help="Include 'comma' and 'stain' predictions in output and overlay.",
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=None,
        help="Save the summary visualization to this path (e.g. output/result.png).",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Skip opening an interactive matplotlib window (useful for headless runs).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.image.exists():
        parser.error(f"Image not found: {args.image}")

    image = load_rgb_image(args.image)
    classifier = DigitClassifier(max_depth=args.depth)
    reader = HighlightReader(
        classifier=classifier,
        include_non_digits=args.include_all,
    )

    crop_result = None
    if args.mode == "receipt":
        cropper = ReceiptCropper()
        crop_result = cropper.process(image)
        highlight_result = reader.process(crop_result.isolated_image)
    else:
        highlight_result = reader.process(image)

    digits = [s.label for s in highlight_result.symbols]
    print(f"Image: {args.image}")
    print(f"Detected {len(highlight_result.symbols)} symbols: {' '.join(digits)}")
    for sym in highlight_result.symbols:
        hex_color = rgb_to_hex(sym.average_rgb)
        print(
            f"  label={sym.label:<5s} conf={sym.confidence:.2f} "
            f"bbox={sym.bbox} area={sym.area:<4d} color={hex_color}"
        )

    should_show = not args.no_show
    if args.save is not None or should_show:
        render_pipeline_figure(
            highlight_result=highlight_result,
            crop_result=crop_result,
            title=f"Receipt Reader — {args.image.name}",
            save_path=args.save,
            show=should_show,
        )
        if args.save is not None:
            print(f"Saved visualization to {args.save}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
