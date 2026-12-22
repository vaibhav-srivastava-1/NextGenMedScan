import sys
from pathlib import Path

import numpy as np
from PIL import Image
import io

from app.imaging.mri import heuristic_reading, label_from_features
from app.scans.infer import assign_distribution
from app.models import Prediction
from app.models import Scan, Patient
from app.reports.pdf import _finding_lines

PASSWORD = "correct1horse"


def _png(color=128, width=64, height=48) -> bytes:
    image = Image.new("L", (width, height), color)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _login(client):
    client.post(
        "/register",
        data={"name": "Ada", "email": "ada@example.com", "password": PASSWORD, "confirm_password": PASSWORD},
    )


def test_feature_rules_cover_each_label():
    assert label_from_features(128, 4, 1, 0, 0, 0) == "No finding"
    assert label_from_features(100, 40, 2, 40, 0.2, 0) == "Ventricular enlargement"
    assert label_from_features(100, 40, 40, 0, 0.1, 0) == "Hemorrhage-like signal"
    assert label_from_features(80, 30, 40, 0, 0, 0.2) == "Mass / lesion"
    assert label_from_features(100, 60, 2, 0, 0, 0) == "White-matter change"
    assert label_from_features(160, 30, 2, 0, 0, 0) == "Edema"


def test_uniform_image_is_an_unvalidated_no_finding():
    label, score = heuristic_reading(np.full((32, 32), 90, dtype=np.uint8))
    assert label == "No finding"
    assert 0 <= score <= 1


def test_distribution_writer_rejects_a_fake_score():
    prediction = Prediction(model_status="not_loaded", scan_id=1)
    try:
        assign_distribution(prediction, [0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2], ["A"] * 7, "resnet50_cxr", "v")
    except ValueError:
        pass
    else:
        raise AssertionError("a vector that does not sum to 1 was stored")
    assert prediction.confidence is None


def test_uncertainty_threshold_boundary_and_surfaces(client, app, session, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path)
    _login(client)
    uploaded = client.post("/analyse", data={"name": "Pat", "modality": "chest_xray",
            "confirm_scan_type": "yes", "image": (io.BytesIO(_png()), "a.png")}, content_type="multipart/form-data")
    scan_id = int(uploaded.headers["Location"].rstrip("/").split("/")[-1])
    scan = session.get(Scan, scan_id)
    prediction = scan.prediction
    prediction.model_status = "ok"
    prediction.primary_finding = "Finding X"
    prediction.severity = "low"
    prediction.ranked_findings = '[{"finding":"Finding X","confidence":0.59}]'
    for confidence, uncertain in ((0.59, True), (0.60, False), (0.61, False)):
        prediction.confidence = confidence
        session.commit()
        page = client.get(f"/result/{scan_id}").get_data(as_text=True)
        assert ("Uncertain - specialist review needed" in page) is uncertain
        assert "Finding X" in page and "59.0%" in page if confidence == 0.59 else "Finding X" in page
        lines = _finding_lines(scan, 0.60)
        assert ("Specialist review needed" in lines) is uncertain
        record_page = client.get("/records").get_data(as_text=True)
        assert ("Uncertain - specialist review needed" in record_page) is uncertain


def test_chest_upload_without_weights_loads_no_model(client, session, app, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path)
    app.config["MODEL_CXR_PATH"] = str(tmp_path / "missing.keras")
    sys.modules.pop("tensorflow", None)
    _login(client)
    response = client.post(
        "/analyse",
        data={"name": "Pat", "modality": "chest_xray",
            "confirm_scan_type": "yes", "image": (io.BytesIO(_png()), "a.png")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    page = response.get_data(as_text=True)
    assert "Model not loaded" in page
    assert "Finding: Pneumonia" not in page
    assert "tensorflow" not in sys.modules
    from app.models import Prediction

    prediction = session.query(Prediction).one()
    assert prediction.model_status == "not_loaded"
    assert prediction.primary_finding is None
    assert prediction.confidence is None
    assert prediction.ranked_findings is None
    assert prediction.gradcam_path is None
    assert client.get(f"/scans/{prediction.scan_id}/gradcam").status_code == 404


def test_new_mri_upload_is_rejected(client, session, app, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path)
    app.config["MODEL_MRI_PATH"] = str(tmp_path / "missing-mri.keras")
    _login(client)
    response = client.post(
        "/analyse",
        data={"name": "Pat", "modality": "brain_mri",
            "confirm_scan_type": "yes", "image": (io.BytesIO(_png(90, 512, 512)), "mri.png")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    page = response.get_data(as_text=True)
    assert response.status_code == 400
    assert "Brain MRI uploads are no longer accepted" in page
    from app.models import Scan
    assert session.query(Scan).count() == 0


def test_training_script_uses_the_agreed_protocol_and_no_flips():
    source = Path("training/train_cxr.py").read_text(encoding="utf-8")
    assert "RandomFlip" not in source
    assert "horizontal_flip" not in source
    assert "RandomRotation" in source
    assert "HEAD_LEARNING_RATE = 1e-3" in source
    assert "FINE_TUNE_LEARNING_RATE = 1e-5" in source
    assert "EPOCHS = 30" in source
    assert "BATCH_SIZE = 32" in source
    assert "EarlyStopping" in source
    assert 'CONV_BLOCK = "conv5"' in source
    assert "clean_image" in source
    assert "add_kaggle_training_only" in source
    model_source = Path("app/imaging/cxr.py").read_text(encoding="utf-8")
    assert "ResNet50" in model_source
    assert 'Dense(256, activation="relu")' in model_source
    assert "Dropout(0.5)" in model_source
    assert 'activation="softmax"' in model_source
    assert 'GRAD_CAM_LAYER = "conv5_block3_out"' in model_source
    import training.train_cxr

    assert "tensorflow" not in sys.modules
