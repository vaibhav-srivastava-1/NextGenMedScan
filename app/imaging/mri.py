"""Brain MRI reader.

A saved CNN is used when its file exists. Otherwise a feature heuristic runs.
Heuristic output is not a validated model and is not a probability.
"""

from __future__ import annotations

import logging
import hashlib
from pathlib import Path

import numpy as np

logger = logging.getLogger("medscan.imaging")

_MODEL_CACHE: dict[str, tuple[tuple[bool, int, int, int, str], object | None]] = {}

MRI_CLASSES = (
    "Mass / lesion",
    "Edema",
    "White-matter change",
    "Hemorrhage-like signal",
    "Ventricular enlargement",
    "No finding",
)
HEURISTIC_BANNER = "Heuristic result — not validated"
ARCHITECTURE = "resnet50-gap-dense256-dropout0.5-softmax6"


def build_mri_model(input_size: int = 512):
    """Same head shape as the chest model, with the six MRI labels. Training only."""
    import tensorflow as tf

    inputs = tf.keras.Input(shape=(input_size, input_size, 3))
    base = tf.keras.applications.ResNet50(weights="imagenet", include_top=False, input_tensor=inputs)
    pooled = tf.keras.layers.GlobalAveragePooling2D()(base.output)
    hidden = tf.keras.layers.Dense(256, activation="relu")(pooled)
    dropped = tf.keras.layers.Dropout(0.5)(hidden)
    outputs = tf.keras.layers.Dense(len(MRI_CLASSES), activation="softmax")(dropped)
    return tf.keras.Model(inputs, outputs)


def load_saved_model(path: str | Path):
    model_path = Path(path)
    try:
        stat = model_path.stat()
        digest = hashlib.sha256()
        with model_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        signature = (True, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, digest.hexdigest())
    except OSError:
        signature = (False, 0, 0, 0, "")
    key = str(model_path.resolve())
    cached = _MODEL_CACHE.get(key)
    if cached is not None and cached[0] == signature:
        return cached[1]
    if not signature[0]:
        _MODEL_CACHE[key] = (signature, None)
        return None
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(model_path)
        _MODEL_CACHE[key] = (signature, model)
        return model
    except Exception:
        logger.warning("Could not load brain MRI model from %s", model_path, exc_info=True)
        _MODEL_CACHE[key] = (signature, None)
        return None


def label_from_features(
    mean: float,
    std: float,
    asymmetry: float,
    center_delta: float,
    bright_fraction: float,
    dark_fraction: float,
) -> str:
    """Map measured features to a label.

    NOT VALIDATED. These cuts are display rules for the prototype heuristic.
    They are not a diagnostic model.
    """
    if asymmetry < 8 and std < 25:
        return "No finding"
    if center_delta > 30 and bright_fraction > 0.05:
        return "Ventricular enlargement"
    if asymmetry > 20 and bright_fraction > 0.02:
        return "Hemorrhage-like signal"
    if asymmetry > 20 and dark_fraction > 0.05:
        return "Mass / lesion"
    if std > 50:
        return "White-matter change"
    if mean > 140:
        return "Edema"
    return "No finding"


def feature_score(
    std: float,
    asymmetry: float,
    center_delta: float,
    bright_fraction: float,
    dark_fraction: float,
) -> float:
    """A unitless feature magnitude. Not a probability and not a confidence."""
    raw = max(
        asymmetry / 255.0,
        std / 128.0,
        abs(center_delta) / 255.0,
        bright_fraction,
        dark_fraction,
    )
    return float(min(1.0, max(0.0, raw)))


def measure(image: np.ndarray) -> dict[str, float]:
    gray = image.astype(np.float32)
    height, width = gray.shape
    midpoint = width // 2
    left = gray[:, :midpoint]
    right = np.fliplr(gray[:, midpoint:])
    overlap = min(left.shape[1], right.shape[1])
    asymmetry = float(np.mean(np.abs(left[:, :overlap] - right[:, :overlap])))
    y0, y1 = height // 4, (3 * height) // 4
    x0, x1 = width // 4, (3 * width) // 4
    center = gray[y0:y1, x0:x1]
    mean = float(gray.mean())
    return {
        "mean": mean,
        "std": float(gray.std()),
        "asymmetry": asymmetry,
        "center_delta": float(center.mean() - mean) if center.size else 0.0,
        "bright_fraction": float(np.mean(gray > 220)),
        "dark_fraction": float(np.mean(gray < 40)),
    }


def heuristic_reading(image: np.ndarray) -> tuple[str, float]:
    features = measure(image)
    label = label_from_features(
        features["mean"],
        features["std"],
        features["asymmetry"],
        features["center_delta"],
        features["bright_fraction"],
        features["dark_fraction"],
    )
    score = feature_score(
        features["std"],
        features["asymmetry"],
        features["center_delta"],
        features["bright_fraction"],
        features["dark_fraction"],
    )
    return label, score
