"""Grayscale, 3x3 smooth, CLAHE, longest-side 512, no EXIF.

Training and inference must call clean_image on the same decoded raster.
"""

from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image

TARGET_SIDE = 512


class ImageRejected(ValueError):
    """The bytes are an allowed type but the pixels cannot be used."""


def decode_raster(data: bytes, kind: str) -> np.ndarray:
    """Return a 2-D uint8 grayscale image. Metadata is not kept."""
    if kind == "dicom":
        return _dicom_to_gray(data)
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.mode in {"RGB", "RGBA", "P"}:
                rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
                _reject_if_coloured(rgb)
            gray = image.convert("L")
            raster = np.asarray(gray, dtype=np.uint8)
    except ImageRejected:
        raise
    except Exception as exc:
        raise ImageRejected("The file could not be read as an image.") from exc
    if raster.ndim != 2 or raster.size == 0:
        raise ImageRejected("The image has no pixels.")
    return np.ascontiguousarray(raster)


def smooth_3x3(image: np.ndarray) -> np.ndarray:
    return cv2.blur(image, (3, 3))


def apply_clahe(image: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(image)


def fit_longest_side(image: np.ndarray, side: int = TARGET_SIDE) -> np.ndarray:
    """Scale so the longest side equals `side`, then pad onto a square canvas."""
    height, width = image.shape[:2]
    if height == 0 or width == 0:
        raise ImageRejected("The image has no pixels.")
    longest = max(height, width)
    scale = side / float(longest)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    if max(new_w, new_h) != side:
        if width >= height:
            new_w = side
            new_h = max(1, int(round(height * side / width)))
        else:
            new_h = side
            new_w = max(1, int(round(width * side / height)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)
    canvas = np.zeros((side, side), dtype=np.uint8)
    y = (side - resized.shape[0]) // 2
    x = (side - resized.shape[1]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return canvas


def clean_image(image: np.ndarray) -> np.ndarray:
    """Smoothing, CLAHE, then a 512 square. This is the model input geometry."""
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ImageRejected("Cleaning expects a grayscale uint8 image.")
    return fit_longest_side(apply_clahe(smooth_3x3(image)))


def save_png(image: np.ndarray, path) -> None:
    """Write pixels only. PNG has no EXIF block from the source file."""
    Image.fromarray(image, mode="L").save(path, format="PNG")


def _dicom_to_gray(data: bytes) -> np.ndarray:
    from pydicom import dcmread

    try:
        dataset = dcmread(io.BytesIO(data))
        pixels = dataset.pixel_array
    except Exception as exc:
        raise ImageRejected("The DICOM file could not be read.") from exc
    array = np.asarray(pixels)
    if array.ndim == 3 and array.shape[-1] in {3, 4}:
        rgb = array[..., :3]
        if rgb.dtype != np.uint8:
            rgb = _scale_to_uint8(rgb.astype(np.float32))
        _reject_if_coloured(rgb)
        return cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY)
    if array.ndim != 2:
        raise ImageRejected("Multi-frame DICOM is not supported.")
    slope = float(getattr(dataset, "RescaleSlope", 1) or 1)
    intercept = float(getattr(dataset, "RescaleIntercept", 0) or 0)
    scaled = array.astype(np.float32) * slope + intercept
    photometric = str(getattr(dataset, "PhotometricInterpretation", "MONOCHROME2"))
    if photometric == "MONOCHROME1" and scaled.size:
        scaled = float(scaled.max()) - scaled
    return _scale_to_uint8(scaled)


def _scale_to_uint8(array: np.ndarray) -> np.ndarray:
    finite = np.nan_to_num(array.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    low = float(finite.min()) if finite.size else 0.0
    high = float(finite.max()) if finite.size else 0.0
    if high <= low:
        return np.zeros(finite.shape, dtype=np.uint8)
    scaled = (finite - low) / (high - low) * 255.0
    return np.ascontiguousarray(scaled.round().astype(np.uint8))


def _reject_if_coloured(rgb: np.ndarray) -> None:
    spread = float((rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2).astype(np.int16)).mean())
    from flask import current_app, has_app_context

    threshold = float(current_app.config.get("COLOUR_SPREAD_THRESHOLD", 15)) if has_app_context() else 15.0
    if spread > threshold:
        raise ImageRejected("Clearly coloured images are not accepted.")
