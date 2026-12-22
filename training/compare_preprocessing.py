from __future__ import annotations

import argparse
from pathlib import Path

from app.imaging.preprocess import apply_clahe, decode_raster, fit_longest_side, save_png, smooth_3x3


def main():
    parser = argparse.ArgumentParser(description="Compare preprocessing variants; output images only, no metrics.")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.input.read_bytes()
    kind = "dicom" if args.input.suffix.lower() == ".dcm" else "jpeg" if args.input.suffix.lower() in {".jpg", ".jpeg"} else "png"
    image = decode_raster(raw, kind)
    args.output.mkdir(parents=True, exist_ok=True)
    variants = {
        "baseline_smoothing_and_clahe": apply_clahe(smooth_3x3(image)),
        "no_smoothing_with_clahe": apply_clahe(image),
        "smoothing_without_clahe": smooth_3x3(image),
        "neither_smoothing_nor_clahe": image,
    }
    for name, variant in variants.items():
        save_png(fit_longest_side(variant), args.output / f"{name}.png")
    print("Results pending: no trained model inference was run.")


if __name__ == "__main__":
    main()
