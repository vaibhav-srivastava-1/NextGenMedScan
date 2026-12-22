import io
import json

import numpy as np
from sqlalchemy import select

from app.imaging.calibration import (
    apply_temperature,
    fit_temperature,
    load_calibration,
    reliability_bins,
    reliability_svg,
)
from app.models import Prediction

PASSWORD = "correct1horse"


def _png() -> bytes:
    from PIL import Image

    image = Image.new("L", (64, 64), 40)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_temperature_one_keeps_the_distribution_and_heat_flattens_it():
    original = np.array([0.8, 0.2])
    same = apply_temperature(original, 1)
    assert np.allclose(same, original)
    flat = apply_temperature(original, 2)
    assert flat[0] < original[0]
    assert np.isclose(flat.sum(), 1)


def test_overconfident_wrong_predictions_fit_a_temperature_above_one():
    probabilities = np.tile([0.99, 0.01], (8, 1))
    temperature = fit_temperature(probabilities, [1] * 8)
    assert temperature > 1


def test_reliability_bins_skip_empty_ranges():
    bins = reliability_bins([0.05, 0.95], [False, True], bin_count=10)
    assert [item["count"] for item in bins] == [1, 1]
    assert bins[0]["accuracy"] == 0
    assert bins[1]["accuracy"] == 1
    svg = reliability_svg(bins)
    assert svg.count("<rect") == 2
    assert ">1</text>" in svg


def test_missing_or_invalid_calibration_file_is_not_loaded(tmp_path):
    assert load_calibration(tmp_path / "missing.json") is None
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"temperature": -2, "bins": []}), encoding="utf-8")
    assert load_calibration(bad) is None
    worse = tmp_path / "worse.json"
    worse.write_text(
        json.dumps({"temperature": 1.2, "bins": [{"mean_confidence": 0.2, "accuracy": 1.4, "count": 3}]}),
        encoding="utf-8",
    )
    assert load_calibration(worse) is None


def test_result_without_a_calibration_file_says_not_calibrated(client, app, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path / "uploads")
    app.config["CALIBRATION_CXR_PATH"] = str(tmp_path / "missing.json")
    app.config["MODEL_CXR_PATH"] = str(tmp_path / "missing.keras")
    client.post(
        "/register",
        data={"name": "Ada", "email": "ada@example.com", "password": PASSWORD, "confirm_password": PASSWORD},
    )
    response = client.post(
        "/analyse",
        data={"name": "Pat", "modality": "chest_xray",
            "confirm_scan_type": "yes", "image": (io.BytesIO(_png()), "a.png")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    page = response.get_data(as_text=True)
    assert "Model not loaded" in page
    assert "not calibrated" in page
    assert "Reliability diagram" not in page
    assert "<svg" not in page


def test_diagram_renders_only_the_saved_bins(client, session, app, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path / "uploads")
    calibration = tmp_path / "cxr_calibration.json"
    calibration.write_text(
        json.dumps(
            {
                "temperature": 1.5,
                "bins": [{"mean_confidence": 0.62, "accuracy": 0.25, "count": 4}],
            }
        ),
        encoding="utf-8",
    )
    app.config["CALIBRATION_CXR_PATH"] = str(calibration)
    app.config["MODEL_CXR_PATH"] = str(tmp_path / "missing.keras")
    client.post(
        "/register",
        data={"name": "Ada", "email": "ada@example.com", "password": PASSWORD, "confirm_password": PASSWORD},
    )
    client.post(
        "/analyse",
        data={"name": "Pat", "modality": "chest_xray",
            "confirm_scan_type": "yes", "image": (io.BytesIO(_png()), "a.png")},
        content_type="multipart/form-data",
    )
    prediction = session.scalar(select(Prediction))
    prediction.model_status = "ok"
    prediction.primary_finding = "No finding"
    prediction.confidence = 0.62
    prediction.calibrated = True
    prediction.severity = "none"
    session.commit()
    page = client.get(f"/result/{prediction.scan_id}").get_data(as_text=True)
    assert "Reliability diagram" in page
    assert "1.50" in page
    assert ">4</text>" in page
    assert page.count("<rect") == 1
    assert "0.99" not in page
