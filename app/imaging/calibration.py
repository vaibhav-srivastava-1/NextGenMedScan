"""Temperature scaling and reliability bins.

A calibration file is produced only by a training run. If it is missing or invalid,
callers must show the result as not calibrated.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def apply_temperature(probabilities, temperature: float) -> np.ndarray:
    """Scale a softmax by temperature. T=1 leaves the distribution unchanged."""
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or temperature <= 0:
        raise ValueError("temperature must be a positive number")
    probs = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-12, 1.0)
    scaled = np.power(probs, 1.0 / float(temperature))
    total = float(scaled.sum())
    if total <= 0:
        raise ValueError("probabilities could not be scaled")
    return scaled / total


def fit_temperature(probabilities, labels) -> float:
    """Pick a temperature on a held-out set by minimising mean negative log likelihood."""
    probs = np.asarray(probabilities, dtype=np.float64)
    targets = np.asarray(labels, dtype=int)
    if probs.ndim != 2 or len(probs) == 0 or len(probs) != len(targets):
        raise ValueError("probabilities and labels are required")
    best_temperature = 1.0
    best_loss = float("inf")
    for temperature in np.logspace(-1, 1, 81):
        scaled = np.vstack([apply_temperature(row, float(temperature)) for row in probs])
        chosen = np.clip(scaled[np.arange(len(targets)), targets], 1e-12, 1.0)
        loss = float(-np.mean(np.log(chosen)))
        if loss < best_loss:
            best_loss = loss
            best_temperature = float(temperature)
    return best_temperature


def reliability_bins(confidences, correct, bin_count: int = 10) -> list[dict]:
    """Bin saved outcomes. Empty bins are omitted so the diagram has no invented accuracy."""
    scores = np.asarray(confidences, dtype=np.float64)
    hits = np.asarray(correct, dtype=bool)
    if len(scores) != len(hits):
        raise ValueError("confidences and outcomes must be the same length")
    edges = np.linspace(0.0, 1.0, bin_count + 1)
    rows = []
    for index in range(bin_count):
        low = float(edges[index])
        high = float(edges[index + 1])
        if index == bin_count - 1:
            mask = (scores >= low) & (scores <= high)
        else:
            mask = (scores >= low) & (scores < high)
        count = int(mask.sum())
        if count == 0:
            continue
        rows.append(
            {
                "low": low,
                "high": high,
                "mean_confidence": float(scores[mask].mean()),
                "accuracy": float(hits[mask].mean()),
                "count": count,
            }
        )
    return rows


def save_calibration(path: Path, temperature: float, bins: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"temperature": float(temperature), "bins": bins}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_calibration(path: str | Path) -> dict | None:
    file = Path(path)
    if not file.is_file():
        return None
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
        temperature = data["temperature"]
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or temperature <= 0:
            return None
        bins = []
        for item in data.get("bins", []):
            mean_confidence = float(item["mean_confidence"])
            accuracy = float(item["accuracy"])
            count = int(item["count"])
            if not (0.0 <= mean_confidence <= 1.0 and 0.0 <= accuracy <= 1.0 and count >= 0):
                return None
            bins.append(
                {
                    "mean_confidence": mean_confidence,
                    "accuracy": accuracy,
                    "count": count,
                }
            )
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None
    return {"temperature": float(temperature), "bins": bins}


def reliability_svg(bins: list[dict]) -> str:
    """Draw accuracy against confidence. Bar heights are the saved accuracies."""
    width, height = 320, 200
    left, bottom = 36, 32
    plot_w, plot_h = 260, 140
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        'role="img" aria-label="Reliability diagram">',
        f'<line x1="{left}" y1="{bottom + plot_h}" x2="{left + plot_w}" y2="{bottom}" '
        'stroke="currentColor" stroke-dasharray="4 4"/>',
    ]
    count = len(bins)
    if count:
        bar_w = plot_w / count
        for index, item in enumerate(bins):
            bar_h = float(item["accuracy"]) * plot_h
            x = left + index * bar_w
            y = bottom + plot_h - bar_h
            parts.append(
                f'<rect x="{x:.2f}" y="{y:.2f}" width="{max(bar_w - 4, 1):.2f}" '
                f'height="{bar_h:.2f}" fill="currentColor"/>'
            )
            parts.append(
                f'<text x="{x + 2:.2f}" y="{bottom + plot_h + 16}" font-size="11">'
                f'{int(item["count"])}</text>'
            )
    parts.append("</svg>")
    return "".join(parts)
