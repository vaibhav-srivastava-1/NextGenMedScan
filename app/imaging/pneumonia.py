"""Optional experimental binary pneumonia model; independent of the seven-class model."""
import json
import hashlib
from pathlib import Path

import numpy as np

from app.imaging.cxr import model_input_from_gray, grad_cam_overlay

_ARTIFACT_CACHE: dict[tuple[str, tuple[bool, int, int, int, str], tuple[bool, int, int, int, str]], tuple | None] = {}
_MODEL_CACHE: dict[str, tuple[tuple[bool, int, int, int, str], object | None]] = {}


def _signature(path: Path) -> tuple[bool, int, int, int, str]:
    try:
        stat = path.stat()
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return True, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, digest.hexdigest()
    except OSError:
        return False, 0, 0, 0, ""


def load_artifacts(model_path, metrics_path):
    model_file, metrics_file = Path(model_path), Path(metrics_path)
    model_key = str(model_file.resolve())
    model_signature = _signature(model_file)
    metrics_signature = _signature(metrics_file)
    key = (model_key, model_signature, metrics_signature)
    if key in _ARTIFACT_CACHE:
        return _ARTIFACT_CACHE[key]
    if not model_file.is_file() or not metrics_file.is_file():
        _ARTIFACT_CACHE[key] = None
        return None
    try:
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        threshold = float(metrics["threshold"])
        adult = metrics.get("adult", metrics["adults"] if "adults" in metrics else None)
        child = metrics.get("child", metrics["children"] if "children" in metrics else None)
        if not isinstance(adult, dict) or not isinstance(child, dict):
            return None
        if not 0 <= threshold <= 1:
            return None
        for group in (adult, child):
            if not 0 <= float(group["sensitivity"]) <= 1 or not 0 <= float(group["specificity"]) <= 1:
                return None
        cached_model = _MODEL_CACHE.get(model_key)
        if cached_model is not None and cached_model[0] == model_signature:
            model = cached_model[1]
        else:
            try:
                import tensorflow as tf
                model = tf.keras.models.load_model(model_file)
            except Exception:
                _MODEL_CACHE[model_key] = (model_signature, None)
                raise
            _MODEL_CACHE[model_key] = (model_signature, model)
        if model is None:
            _ARTIFACT_CACHE[key] = None
            return None
        if int(model.output_shape[-1]) != 1:
            _ARTIFACT_CACHE[key] = None
            return None
        result = model, threshold, adult, child
        _ARTIFACT_CACHE[key] = result
        return result
    except Exception:
        _ARTIFACT_CACHE[key] = None
        return None


def predict(model, gray):
    values = np.asarray(model.predict(model_input_from_gray(gray)[None, ...], verbose=0)[0]).reshape(-1)
    if len(values) != 1:
        raise ValueError("Pneumonia model must return one sigmoid value")
    return float(values[0])
