# Receipt-Reader

This was **Krzysztof Jurkiewicz** & **Dominik Białecki** Collage project. Feel free to use any part of it.

What is worth looking at? definatelly files **step_two.py** *(now `src/receipt_reader/highlight_reader.py`)* which runs independantly and **CART**.py *(now `src/receipt_reader/classifier.py`)* which is the core for cumbers recogintion

---

A classical computer-vision prototype written in **Python** with **scikit-image** and **scikit-learn** (November 2016) for splitting paper grocery receipts: mark each person's items with colored highlighters, photograph the receipt, isolate the highlighted prices, strip out the highlighter ink, and classify the printed digits using **Hu invariant moments** and a **CART decision tree**.

![Full Receipt Pipeline](docs/receipt_pipeline.png)

## Highlight Extraction & Digit Recognition

Because bright neon highlighters (pink, cyan, yellow, green) remain bright in at least one RGB channel while printed thermal ink is dark across all three channels, taking `max(R, G, B)` suppresses every highlighter color at once while preserving the printed digits.

### Multi-Color Highlight Strip

![Multi-Color Highlight](docs/highlight_multi_color.png)

### Single-Color Highlight Strip

![Single-Color Highlight](docs/highlight_single_color.png)

## How the Pipeline Works

1. **Receipt & Highlight Isolation (`receipt_cropper.py`)** — Thresholds bright pixels (`min(R, G, B)`) and fills holes to separate the white receipt sheet from the desk background, then detects colored highlighter ink via per-pixel L1 distance from grayscale mean.
2. **Highlighter Removal & Binarization (`highlight_reader.py`)** — Crops the largest highlighted region, erases highlighter ink using `max(R, G, B) / 255`, stretches contrast across the `10th–40th` percentiles, and applies **Otsu thresholding** with morphological cleanup.
3. **Hu Moments + CART Classification (`classifier.py`, `hu_generator.py`)** — Extracts 4-connected foreground components, computes their 7 scale- and rotation-invariant **Hu moments**, and classifies each blob as a digit (`0`–`9`), `comma`, or `stain` with a `DecisionTreeClassifier` trained on 202 bundled Hu-moment samples (from `assets/training_digits/`). Each detected symbol also records its average background RGB color so prices can be grouped by highlighter color.

> **Note on classic Hu moments:** Because Hu moments are rotation-invariant, visually symmetric digits such as `6` and `9` share nearly identical moment vectors, and adjacent characters that touch after thresholding are merged into a single blob. The cleaned codebase intentionally preserves this original classical CV + CART approach rather than replacing it with modern OCR.

## Setup & Usage

Requires **Python 3.10+** and [uv](https://docs.astral.sh/uv/).

### 1. Install Dependencies

```bash
uv sync
```

### 2. Run on a Full Receipt (Stage 1 + Stage 2)

```bash
uv run receipt-reader assets/receipts/receipt_08.jpg
```

### 3. Run on a Cropped Highlight Patch (Stage 2 only)

```bash
uv run receipt-reader assets/highlights/plamka_04.jpg --mode highlight
```

### Useful Options

```bash
# Save the pipeline visualization without opening a GUI window
uv run receipt-reader assets/highlights/plamka_01.jpg --mode highlight --save output/result.png --no-show

# Include 'comma' and 'stain' predictions alongside digits
uv run receipt-reader assets/highlights/plamka_01.jpg --mode highlight --include-all --no-show

# Recompute Hu moment vectors from the labeled training crops
uv run python -m receipt_reader.hu_generator assets/training_digits

# Run tests
uv run pytest
```

## Project Structure

```text
.
├── pyproject.toml                   # uv / Python project configuration & CLI entrypoint
├── src/receipt_reader/
│   ├── cli.py                       # CLI runner (`receipt-reader`)
│   ├── receipt_cropper.py           # Stage 1: receipt paper & highlight zone isolation
│   ├── highlight_reader.py          # Stage 2: color erasure, Otsu binarization, symbol extraction
│   ├── classifier.py                # CART decision tree + bundled 202-sample Hu moment dataset
│   ├── hu_generator.py              # Extracts Hu moments from labeled digit crops
│   ├── image_utils.py               # Vectorized color-distance, masking, and footprint helpers
│   └── visualize.py                 # Multi-panel matplotlib pipeline summary renderer
├── assets/
│   ├── receipts/                    # 15 sample full receipt photos
│   ├── highlights/                  # 14 sample cropped highlight strips
│   └── training_digits/             # 203 labeled digit / comma / stain crops
├── tests/
│   └── test_pipeline.py             # Unit & end-to-end pipeline tests
└── docs/                            # Pipeline figures used in this README
```
