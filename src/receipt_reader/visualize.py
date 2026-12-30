"""Matplotlib summary visualizations for the receipt-reading pipeline."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.patches as mpatches
import numpy as np

from receipt_reader.highlight_reader import DetectedSymbol, HighlightResult
from receipt_reader.receipt_cropper import ReceiptCropResult


def _hide_axes(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("#cccccc")
        spine.set_linewidth(0.8)


def _draw_symbol_annotations(ax, symbols: list[DetectedSymbol]) -> None:
    for sym in symbols:
        minr, minc, maxr, maxc = sym.bbox
        edge = "#2563eb" if sym.label.isdigit() else "#9ca3af"
        rect = mpatches.Rectangle(
            (minc, minr),
            maxc - minc,
            maxr - minr,
            fill=False,
            edgecolor=edge,
            linewidth=1.6,
        )
        ax.add_patch(rect)
        ax.text(
            minc,
            max(0, minr - 3),
            sym.label,
            color="#ffffff",
            fontsize=8,
            fontweight="bold",
            bbox={"facecolor": edge, "edgecolor": "none", "pad": 1.2, "alpha": 0.9},
            verticalalignment="bottom",
        )


def render_pipeline_figure(
    highlight_result: HighlightResult,
    crop_result: ReceiptCropResult | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Render a clean multi-panel pipeline summary figure and optionally save or show it."""
    if not show:
        matplotlib.use("Agg", force=False)
    from matplotlib import pyplot as plt

    if crop_result is not None:
        fig, axes = plt.subplots(1, 4, figsize=(15, 5.2), dpi=140)
        panels: list[tuple[np.ndarray, str, str | None]] = [
            (crop_result.original, "1. Original Receipt", None),
            (crop_result.isolated_image, "2. Isolated Highlight", None),
            (highlight_result.cropped_highlight, "3. Cropped Region", None),
            (highlight_result.binary_mask, "4. Otsu + CART Digits", "gray"),
        ]
    else:
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 5.0), dpi=140)
        panels = [
            (highlight_result.source_image, "1. Highlight Input", None),
            (highlight_result.erased_colors, "2. Color Erased", "gray"),
            (highlight_result.binary_mask, "3. Otsu + CART Digits", "gray"),
        ]

    for ax, (img, panel_title, cmap) in zip(axes, panels):
        ax.imshow(img, cmap=cmap)
        ax.set_title(panel_title, fontsize=11, fontweight="bold", pad=8)
        _hide_axes(ax)

    _draw_symbol_annotations(axes[-1], highlight_result.symbols)

    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    else:
        fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")

    if show:
        plt.show()
    else:
        plt.close(fig)
