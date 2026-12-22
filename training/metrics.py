"""Metrics written only after a real test-set run. This module stores nothing by itself."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def confusion_matrix(y_true, y_pred, class_count: int) -> list[list[int]]:
    matrix = np.zeros((class_count, class_count), dtype=int)
    for truth, predicted in zip(y_true, y_pred):
        matrix[int(truth), int(predicted)] += 1
    return matrix.tolist()


def macro_prf(matrix: list[list[int]]) -> dict[str, float]:
    array = np.asarray(matrix, dtype=float)
    count = array.shape[0]
    precisions = []
    recalls = []
    f1_scores = []
    for index in range(count):
        support_pred = float(array[:, index].sum())
        support_true = float(array[index, :].sum())
        hit = float(array[index, index])
        precision = hit / support_pred if support_pred else 0.0
        recall = hit / support_true if support_true else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
    correct = float(np.trace(array))
    total = float(array.sum())
    return {
        "accuracy": (correct / total) if total else 0.0,
        "precision": float(np.mean(precisions)) if precisions else 0.0,
        "recall": float(np.mean(recalls)) if recalls else 0.0,
        "f1": float(np.mean(f1_scores)) if f1_scores else 0.0,
    }


def binary_auc(labels, scores) -> float:
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    positive = scores[labels == 1]
    negative = scores[labels == 0]
    if positive.size == 0 or negative.size == 0:
        return float("nan")
    wins = 0.0
    for score in positive:
        wins += float(np.sum(score > negative))
        wins += 0.5 * float(np.sum(score == negative))
    return wins / float(positive.size * negative.size)


def macro_auc(y_true, probabilities) -> float:
    truths = np.asarray(y_true, dtype=int)
    probs = np.asarray(probabilities, dtype=float)
    scores = []
    for index in range(probs.shape[1]):
        labels = (truths == index).astype(int)
        if labels.min() == labels.max():
            continue
        scores.append(binary_auc(labels, probs[:, index]))
    if not scores:
        return float("nan")
    return float(np.mean(scores))


def write_metrics(path: Path, y_true, probabilities) -> dict:
    """Persist test-set metrics. Call this only with predictions from a finished run."""
    probs = np.asarray(probabilities, dtype=float)
    y_pred = probs.argmax(axis=1)
    matrix = confusion_matrix(y_true, y_pred, probs.shape[1])
    payload = macro_prf(matrix)
    payload["auc_roc"] = macro_auc(y_true, probs)
    payload["confusion_matrix"] = matrix
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
