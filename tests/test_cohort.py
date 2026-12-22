from pathlib import Path

from training.cohort import (
    add_kaggle_training_only,
    cap_no_finding,
    class_weights,
    rows_from_kaggle_tree,
    rows_from_nih_csv,
    single_label,
    split_nih,
    split_patients,
)
from training.metrics import binary_auc, confusion_matrix, macro_prf, write_metrics


NIH = """Image Index,Finding Labels,Follow-up #,Patient ID,Patient Age,Patient Gender,View Position
0001.png,Effusion,0,1,58,M,PA
0002.png,Effusion|Infiltration,0,1,58,M,PA
0003.png,No Finding,0,2,40,F,PA
0004.png,Consolidation,0,3,40,F,PA
0005.png,Nodule,0,4,50,M,PA
"""


def test_single_label_keeps_one_mapped_finding_or_no_finding():
    assert single_label(["Effusion"]) == "Pleural effusion"
    assert single_label(["Nodule"]) == "Nodule / mass"
    assert single_label(["No Finding"]) == "No finding"
    assert single_label(["Effusion", "Infiltration"]) is None
    assert single_label(["Nodule", "Mass"]) is None
    assert single_label(["Consolidation"]) is None
    assert single_label(["No Finding", "Effusion"]) is None


def test_nih_csv_and_patient_split_keep_a_patient_together():
    rows = rows_from_nih_csv(NIH)
    labels = {row["image"]: row["label"] for row in rows}
    assert labels == {
        "0001.png": "Pleural effusion",
        "0003.png": "No finding",
        "0005.png": "Nodule / mass",
    }
    parts = split_nih(rows, seed=1)
    seen = {}
    for name, group in parts.items():
        for row in group:
            assert row["patient_id"] not in seen
            seen[row["patient_id"]] = name
    assert set(seen) == {"1", "2", "4"}


def test_split_is_disjoint_and_near_70_15_15():
    train, val, test = split_patients([f"p{i}" for i in range(100)], seed=2)
    assert len(train) == 70
    assert len(val) == 15
    assert len(test) == 15
    assert set(train).isdisjoint(val)
    assert set(train).isdisjoint(test)
    assert set(val).isdisjoint(test)


def test_kaggle_rows_stay_in_training(tmp_path):
    (tmp_path / "NORMAL").mkdir()
    (tmp_path / "PNEUMONIA").mkdir()
    Image_placeholder = tmp_path / "NORMAL" / "child.jpg"
    Image_placeholder.write_bytes(b"jpg")
    (tmp_path / "PNEUMONIA" / "ill.png").write_bytes(b"png")
    kaggle = rows_from_kaggle_tree(tmp_path)
    assert {row["label"] for row in kaggle} == {"No finding", "Pneumonia"}
    parts = add_kaggle_training_only({"train": [{"patient_id": "1"}], "val": [], "test": []}, kaggle)
    assert len(parts["train"]) == 3
    assert parts["val"] == []
    assert parts["test"] == []
    assert all(row["source"] == "kaggle" for row in parts["train"] if row.get("source") == "kaggle")


def test_no_finding_cap_and_class_weights_are_training_data_helpers_only():
    rows = ([{"label": "No finding", "n": i} for i in range(8)]
            + [{"label": "Pneumonia", "n": i} for i in range(3)]
            + [{"label": "Atelectasis", "n": i} for i in range(2)])
    capped = cap_no_finding(rows, maximum_ratio=1, seed=9)
    assert sum(row["label"] == "No finding" for row in capped) == 3
    assert sum(row["label"] != "No finding" for row in capped) == 5
    weights = class_weights(capped, ("Pneumonia", "Atelectasis", "No finding"))
    assert weights[0] == weights[2] < weights[1]


def test_metrics_helpers_and_writer(tmp_path):
    matrix = confusion_matrix([0, 1, 1], [0, 1, 0], 2)
    scores = macro_prf(matrix)
    assert scores["accuracy"] == 2 / 3
    assert binary_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1
    out = tmp_path / "metrics.json"
    write_metrics(out, [0, 1], [[0.9, 0.1], [0.2, 0.8]])
    assert out.is_file()
    assert not Path("metrics.json").exists()
