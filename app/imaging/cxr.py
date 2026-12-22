"""Chest X-ray ResNet50 head. Loaded only from a saved model file."""

from __future__ import annotations

import logging
import hashlib
from pathlib import Path

import numpy as np
import cv2

logger = logging.getLogger("medscan.imaging")

_MODEL_CACHE: dict[str, tuple[tuple[bool, int, int, int, str], object | None]] = {}

CXR_CLASSES = (
    "Pneumonia",
    "Pleural effusion",
    "Infiltration",
    "Cardiomegaly",
    "Nodule / mass",
    "Atelectasis",
    "No finding",
)
GRAD_CAM_LAYER = "conv5_block3_out"
ARCHITECTURE = "resnet50-gap-dense256-dropout0.5-softmax7"


MODEL_INPUT_SIZE = 224


def model_gray_to_input(gray: np.ndarray) -> np.ndarray:
    """Resize the app's 512 px cleaned grayscale image to the shared 224 px model tensor."""
    small = resize_model_gray(gray)
    rgb = np.stack([small, small, small], axis=-1).astype(np.float32)
    from tensorflow.keras.applications.resnet50 import preprocess_input
    return preprocess_input(rgb)


def resize_model_gray(gray: np.ndarray) -> np.ndarray:
    """Resize a cleaned image for model input; stored/display image remains untouched."""
    return cv2.resize(gray, (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), interpolation=cv2.INTER_AREA)


def build_cxr_model(input_size: int = MODEL_INPUT_SIZE):
    """ImageNet ResNet50, global average pooling, Dense(256, ReLU), Dropout(0.5), softmax.

    Training calls this. Inference does not build a fresh network.
    """
    import tensorflow as tf

    inputs = tf.keras.Input(shape=(input_size, input_size, 3))
    base = tf.keras.applications.ResNet50(weights="imagenet", include_top=False, input_tensor=inputs)
    pooled = tf.keras.layers.GlobalAveragePooling2D()(base.output)
    hidden = tf.keras.layers.Dense(256, activation="relu")(pooled)
    dropped = tf.keras.layers.Dropout(0.5)(hidden)
    outputs = tf.keras.layers.Dense(len(CXR_CLASSES), activation="softmax")(dropped)
    return tf.keras.Model(inputs, outputs)


def model_input_from_gray(gray: np.ndarray) -> np.ndarray:
    """Shared training, inference, and Grad-CAM input transform."""
    return model_gray_to_input(gray)


def load_saved_model(path: str | Path):
    """Return a Keras model, or None when the file is missing or cannot be loaded."""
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
        logger.warning("Could not load chest X-ray model from %s", model_path, exc_info=True)
        _MODEL_CACHE[key] = (signature, None)
        return None


def predict_probabilities(model, gray: np.ndarray) -> np.ndarray:
    batch = model_input_from_gray(gray)[None, ...]
    probabilities = np.asarray(model.predict(batch, verbose=0)[0], dtype=np.float64)
    return probabilities


def grad_cam_overlay(model, gray: np.ndarray) -> np.ndarray | None:
    """Grad-CAM on conv5_block3_out for the top class. Returns an RGB uint8 overlay.

    For a softmax head the gradient is taken from the class score before softmax,
    because the probability is flat near 100% and would give a blank map.
    Returns None when a softmax model has no positive evidence to show.
    """
    import tensorflow as tf

    conv_layer = model.get_layer(GRAD_CAM_LAYER)
    head = model.layers[-1]
    softmax_head = getattr(head, "activation", None) is tf.keras.activations.softmax and hasattr(head, "kernel")
    outputs = [conv_layer.output, model.output]
    if softmax_head:
        outputs.append(head.input)
    grad_model = tf.keras.Model(model.inputs, outputs)
    image = tf.constant(model_input_from_gray(gray)[None, ...])
    with tf.GradientTape() as tape:
        results = grad_model(image, training=False)
        conv_out, predictions = results[0], results[1]
        index = tf.argmax(predictions[0])
        scores = predictions
        if softmax_head:
            scores = tf.matmul(results[2], head.kernel)
            if head.use_bias:
                scores = scores + head.bias
        chosen = scores[:, index]
    gradients = tape.gradient(chosen, conv_out)
    weights = tf.reduce_mean(gradients, axis=(1, 2))
    cam = tf.reduce_sum(weights[:, None, None, :] * conv_out, axis=-1)
    cam = tf.maximum(cam[0], 0)
    if softmax_head:
        peak = tf.reduce_max(cam)
        if not peak > 0:
            return None
        cam = cam / peak
    else:
        cam = cam / (tf.reduce_max(cam) + tf.constant(1e-8))
    cam = tf.image.resize(cam[..., None], (gray.shape[0], gray.shape[1])).numpy()[..., 0]
    heat = np.uint8(255 * np.clip(cam, 0, 1))
    import cv2

    color = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    return np.uint8(0.6 * base + 0.4 * color)
