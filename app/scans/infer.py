"""Fill a prediction from a loaded model, or leave it empty.

Chest X-ray without weights stays "not_loaded". Brain MRI without weights uses the
feature heuristic and is marked not validated. Nothing here invents a softmax.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
from flask import current_app
from PIL import Image

from app.imaging.calibration import apply_temperature, load_calibration
from app.imaging.cxr import ARCHITECTURE as CXR_ARCHITECTURE
from app.imaging.cxr import CXR_CLASSES, grad_cam_overlay, load_saved_model as load_cxr
from app.imaging.cxr import predict_probabilities
from app.imaging.mri import ARCHITECTURE as MRI_ARCHITECTURE
from app.imaging.mri import HEURISTIC_BANNER, MRI_CLASSES, heuristic_reading, load_saved_model as load_mri
from app.models import Prediction, Scan
from app.severity import severity_for

logger = logging.getLogger("medscan.imaging")


def apply_inference(scan: Scan, cleaned: np.ndarray) -> None:
    prediction = scan.prediction
    if prediction is None:
        return
    if scan.modality == "chest_xray":
        _apply_loaded_model(
            scan,
            cleaned,
            load_cxr(current_app.config["MODEL_CXR_PATH"]),
            CXR_CLASSES,
            "resnet50_cxr",
            CXR_ARCHITECTURE,
            current_app.config["CALIBRATION_CXR_PATH"],
        )
        return
    if scan.modality == "brain_mri":
        model = load_mri(current_app.config["MODEL_MRI_PATH"])
        if model is None:
            _apply_heuristic(prediction, cleaned)
            return
        _apply_loaded_model(
            scan,
            cleaned,
            model,
            MRI_CLASSES,
            "resnet50_mri",
            MRI_ARCHITECTURE,
            current_app.config["CALIBRATION_MRI_PATH"],
        )
        return
    _mark_not_loaded(prediction)


def assign_distribution(prediction: Prediction, probabilities, class_names, model_name: str, model_version: str) -> None:
    """Store a real softmax. Rejects vectors that are not a probability distribution."""
    probs = [float(value) for value in probabilities]
    if len(probs) != len(class_names):
        raise ValueError("probability length does not match the class list")
    if any(value < 0 or value > 1 for value in probs) or abs(sum(probs) - 1.0) > 1e-3:
        raise ValueError("probabilities must be a softmax")
    order = sorted(range(len(probs)), key=lambda index: probs[index], reverse=True)
    top = order[0]
    prediction.model_status = "ok"
    prediction.model_name = model_name
    prediction.model_version = model_version
    prediction.primary_finding = class_names[top]
    prediction.confidence = probs[top]
    prediction.severity = severity_for(class_names[top], probs[top])
    prediction.ranked_findings = json.dumps(
        [{"finding": class_names[index], "confidence": probs[index]} for index in order]
    )
    prediction.heuristic_score = None


def _apply_loaded_model(scan, cleaned, model, class_names, model_name, model_version, calibration_path) -> None:
    prediction = scan.prediction
    if model is None:
        _mark_not_loaded(prediction)
        return
    try:
        probabilities = predict_probabilities(model, cleaned)
        calibration = load_calibration(calibration_path)
        if calibration is None:
            prediction.calibrated = False
        else:
            probabilities = apply_temperature(probabilities, calibration["temperature"])
            prediction.calibrated = True
        assign_distribution(prediction, probabilities, class_names, model_name, model_version)
    except Exception:
        logger.warning("Inference failed for scan %s", scan.stored_name, exc_info=True)
        _mark_not_loaded(prediction)
        return
    try:
        overlay = grad_cam_overlay(model, cleaned)
        if overlay is None:
            prediction.gradcam_path = None
            return
        path = Path(scan.storage_path).with_name(f"{scan.stored_name}.gradcam.png")
        Image.fromarray(overlay, mode="RGB").save(path, format="PNG")
        prediction.gradcam_path = str(path)
    except Exception:
        logger.warning("Grad-CAM failed for scan %s", scan.stored_name, exc_info=True)
        prediction.gradcam_path = None


def _apply_heuristic(prediction: Prediction, cleaned: np.ndarray) -> None:
    label, score = heuristic_reading(cleaned)
    prediction.model_status = "heuristic"
    prediction.model_name = "feature-heuristic"
    prediction.model_version = HEURISTIC_BANNER
    prediction.primary_finding = label
    prediction.confidence = None
    prediction.severity = None
    prediction.ranked_findings = None
    prediction.gradcam_path = None
    prediction.heuristic_score = score
    prediction.calibrated = False


def _mark_not_loaded(prediction: Prediction) -> None:
    prediction.model_status = "not_loaded"
    prediction.model_name = None
    prediction.model_version = None
    prediction.primary_finding = None
    prediction.confidence = None
    prediction.severity = None
    prediction.ranked_findings = None
    prediction.gradcam_path = None
    prediction.heuristic_score = None
    prediction.calibrated = False
