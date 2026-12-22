"""NIH single-label selection and the patient-level split.

Kaggle pneumonia images are all from children, so they are added to training only.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

NIH_TO_LABEL = {
    "Pneumonia": "Pneumonia",
    "Effusion": "Pleural effusion",
    "Infiltration": "Infiltration",
    "Cardiomegaly": "Cardiomegaly",
    "Nodule": "Nodule / mass",
    "Mass": "Nodule / mass",
    "Atelectasis": "Atelectasis",
    "No Finding": "No finding",
}

TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15


def single_label(raw_findings: list[str]) -> str | None:
    """Keep an image only when it has one mapped finding, or No Finding and nothing else."""
    names = [name.strip() for name in raw_findings if name and name.strip()]
    positives = [name for name in names if name != "No Finding"]
    if "No Finding" in names and positives:
        return None
    if not positives:
        return "No finding" if not names or names == ["No Finding"] else None
    if len(positives) != 1:
        return None
    return NIH_TO_LABEL.get(positives[0])


def rows_from_nih_csv(source: str | Path) -> list[dict]:
    if isinstance(source, Path) or (isinstance(source, str) and Path(source).is_file()):
        handle = open(source, newline="", encoding="utf-8")
        close = True
    else:
        import io

        handle = io.StringIO(source)
        close = False
    try:
        reader = csv.DictReader(handle)
        rows = []
        for record in reader:
            label = single_label((record.get("Finding Labels") or "").split("|"))
            if label is None:
                continue
            rows.append(
                {
                    "image": record["Image Index"],
                    "patient_id": str(record["Patient ID"]),
                    "label": label,
                    "source": "nih",
                }
            )
        return rows
    finally:
        if close:
            handle.close()


def split_patients(patient_ids, seed: int = 42) -> tuple[list, list, list]:
    """Patient-level 70/15/15. No patient id is placed in more than one part."""
    unique = sorted({str(patient_id) for patient_id in patient_ids})
    rng = random.Random(seed)
    rng.shuffle(unique)
    count = len(unique)
    train_count = int(round(count * TRAIN_FRACTION))
    val_count = int(round(count * VAL_FRACTION))
    if train_count + val_count > count:
        val_count = max(0, count - train_count)
    train = unique[:train_count]
    val = unique[train_count : train_count + val_count]
    test = unique[train_count + val_count :]
    return train, val, test


def split_nih(rows: list[dict], seed: int = 42) -> dict[str, list[dict]]:
    train_ids, val_ids, test_ids = split_patients([row["patient_id"] for row in rows], seed)
    groups = {"train": set(train_ids), "val": set(val_ids), "test": set(test_ids)}
    parts = {"train": [], "val": [], "test": []}
    for row in rows:
        for name, ids in groups.items():
            if row["patient_id"] in ids:
                parts[name].append(row)
                break
    return parts


def rows_from_kaggle_tree(root: Path) -> list[dict]:
    rows = []
    for folder_name, label in (("NORMAL", "No finding"), ("PNEUMONIA", "Pneumonia")):
        folder = root / folder_name
        if not folder.is_dir():
            continue
        for path in sorted(folder.rglob("*")):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            rows.append(
                {
                    "image": str(path),
                    "patient_id": f"kaggle:{path.stem}",
                    "label": label,
                    "source": "kaggle",
                }
            )
    return rows


def add_kaggle_training_only(parts: dict[str, list[dict]], kaggle_rows: list[dict]) -> dict[str, list[dict]]:
    """Pediatric Kaggle images never enter validation or test."""
    merged = {name: list(rows) for name, rows in parts.items()}
    merged["train"].extend(kaggle_rows)
    return merged


def cap_no_finding(rows: list[dict], maximum_ratio: float = 1.0, seed: int = 42) -> list[dict]:
    """Cap training-only No finding rows to a ratio of the largest positive class."""
    if maximum_ratio <= 0:
        raise ValueError("maximum_ratio must be positive")
    counts = {}
    for row in rows:
        counts[row["label"]] = counts.get(row["label"], 0) + 1
    positive_max = max((count for label, count in counts.items() if label != "No finding"), default=0)
    limit = int(positive_max * maximum_ratio)
    no_finding = [row for row in rows if row["label"] == "No finding"]
    if len(no_finding) <= limit:
        return list(rows)
    rng = random.Random(seed)
    kept = set(id(row) for row in rng.sample(no_finding, limit))
    return [row for row in rows if row["label"] != "No finding" or id(row) in kept]


def class_weights(rows: list[dict], classes: tuple[str, ...]) -> dict[int, float]:
    counts = [sum(row["label"] == label for row in rows) for label in classes]
    total = sum(counts)
    present = sum(count > 0 for count in counts)
    return {index: (total / (present * count) if count else 0.0) for index, count in enumerate(counts)}
