import json

from app.imaging.pneumonia import load_artifacts
from app.imaging.pneumonia import predict
import numpy as np
import io
from PIL import Image


def test_experimental_page_reports_missing_model_without_score(client, app, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path)
    app.config["PNEUMONIA_MODEL_PATH"] = str(tmp_path / "missing.keras")
    app.config["PNEUMONIA_METRICS_PATH"] = str(tmp_path / "missing.json")
    client.post("/register", data={"name":"Ada", "email":"experimental@example.com", "password":"correct1horse", "confirm_password":"correct1horse"})
    page = client.get("/pneumonia-check").get_data(as_text=True)
    assert "Model not loaded" in page
    assert "Score" not in page
    image = Image.new("L", (32, 32), 90)
    payload = io.BytesIO()
    image.save(payload, format="PNG")
    response = client.post("/pneumonia-check", data={"name":"Pat", "patient_group":"child", "confirm_frontal":"yes", "image":(io.BytesIO(payload.getvalue()), "frontal.png")}, content_type="multipart/form-data")
    page = response.get_data(as_text=True)
    assert response.status_code == 200
    assert "Model not loaded" in page
    assert "Score" not in page
    assert "normal" not in page.lower()


def test_experimental_result_uses_threshold_and_is_saved(client, session, app, tmp_path, monkeypatch):
    app.config["UPLOAD_FOLDER"] = str(tmp_path)
    app.config["REPORT_FOLDER"] = str(tmp_path / "reports")
    client.post("/register", data={"name":"Ada", "email":"result-experimental@example.com", "password":"correct1horse", "confirm_password":"correct1horse"})
    monkeypatch.setattr("app.imaging.pneumonia.load_artifacts", lambda *_: (object(), 0.6, {"sensitivity":0.8,"specificity":0.7}, {"sensitivity":0.75,"specificity":0.65}))
    monkeypatch.setattr("app.imaging.pneumonia.predict", lambda *_: 0.6)
    image = Image.new("L", (32, 32), 80)
    payload = io.BytesIO()
    image.save(payload, format="PNG")
    response = client.post("/pneumonia-check", data={"name":"Pat", "patient_group":"adult", "confirm_frontal":"yes", "image":(io.BytesIO(payload.getvalue()),"frontal.png")}, content_type="multipart/form-data", follow_redirects=True)
    page = response.get_data(as_text=True)
    assert "Signs of pneumonia" in page
    assert "60.0%" in page
    assert "normal" not in page.lower()
    from app.models import PneumoniaCheck
    check = session.query(PneumoniaCheck).one()
    assert check.score == 0.6 and check.threshold == 0.6
    scan_id = check.scan_id
    gradcam = tmp_path / "pneumonia.gradcam.png"
    Image.new("RGB", (32, 32), (255, 0, 0)).save(gradcam)
    check.gradcam_path = str(gradcam)
    session.commit()
    result_page = client.get(f"/result/{scan_id}").get_data(as_text=True)
    assert "Pneumonia check (experimental)" in result_page
    assert "Model not loaded" not in result_page
    records = client.get("/records").get_data(as_text=True)
    assert "frontal.png" in records
    assert "Experimental: Signs of pneumonia (60.0%)" in records
    report_response = client.post(f"/result/{scan_id}/report")
    from pypdf import PdfReader
    pdf_response = client.get(report_response.headers["Location"])
    pdf_text = " ".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(pdf_response.data)).pages)
    assert "Pneumonia check (experimental)" in pdf_text
    assert "Signs of pneumonia" in pdf_text
    assert "False alarms and missed cases are possible" in pdf_text
    assert "Model not loaded" not in pdf_text
    assert "not calibrated" not in pdf_text
    assert "X-ray" in pdf_text
    assert "Pneumonia heatmap" in pdf_text
    assert "Experimental seven-class check" not in pdf_text
    assert len(PdfReader(io.BytesIO(pdf_response.data)).pages[0].images) >= 2


def test_signed_in_navigation_links_to_pneumonia_check(client):
    client.post("/register", data={"name":"Ada", "email":"nav-pneumonia@example.com", "password":"correct1horse", "confirm_password":"correct1horse"})
    page = client.get("/analyse").get_data(as_text=True)
    assert 'href="/pneumonia-check"' in page
    assert "Pneumonia check" in page


def test_experimental_below_threshold_says_no_signs_not_normal(client, session, app, tmp_path, monkeypatch):
    app.config["UPLOAD_FOLDER"] = str(tmp_path)
    client.post("/register", data={"name":"Ada", "email":"below-experimental@example.com", "password":"correct1horse", "confirm_password":"correct1horse"})
    monkeypatch.setattr("app.imaging.pneumonia.load_artifacts", lambda *_: (object(), 0.6, {"sensitivity":0.8,"specificity":0.7}, {"sensitivity":0.75,"specificity":0.65}))
    monkeypatch.setattr("app.imaging.pneumonia.predict", lambda *_: 0.59)
    payload = io.BytesIO()
    Image.new("L", (32, 32), 80).save(payload, format="PNG")
    response = client.post("/pneumonia-check", data={"name":"Pat", "patient_group":"child", "confirm_frontal":"yes", "image":(io.BytesIO(payload.getvalue()),"frontal.png")}, content_type="multipart/form-data", follow_redirects=True)
    page = response.get_data(as_text=True)
    assert "No pneumonia signs detected" in page
    assert "59.0%" in page
    assert "normal" not in page.lower()


def test_experimental_model_requires_both_model_and_metrics(tmp_path):
    assert load_artifacts(tmp_path / "missing.keras", tmp_path / "missing.json") is None
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({"threshold": 0.5, "adult": {}, "child": {}}), encoding="utf-8")
    assert load_artifacts(tmp_path / "missing.keras", metrics) is None


def test_experimental_loader_accepts_real_plural_metrics_keys(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    model_path = tmp_path / "pneumonia.keras"
    model_path.touch()
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({"threshold": 0.34, "adults": {"sensitivity": 0.74, "specificity": 0.83}, "children": {"sensitivity": 1.0, "specificity": 0.42}}), encoding="utf-8")
    model = SimpleNamespace(output_shape=(None, 1))
    monkeypatch.setitem(sys.modules, "tensorflow", SimpleNamespace(keras=SimpleNamespace(models=SimpleNamespace(load_model=lambda _path: model))))
    loaded = load_artifacts(model_path, metrics)
    assert loaded == (model, 0.34, {"sensitivity": 0.74, "specificity": 0.83}, {"sensitivity": 1.0, "specificity": 0.42})


def test_experimental_page_displays_adult_and_child_metrics(client, monkeypatch):
    client.post("/register", data={"name":"Ada", "email":"metrics-experimental@example.com", "password":"correct1horse", "confirm_password":"correct1horse"})
    monkeypatch.setattr(
        "app.imaging.pneumonia.load_artifacts",
        lambda *_: (object(), 0.4, {"sensitivity": 0.91, "specificity": 0.82}, {"sensitivity": 0.77, "specificity": 0.68}),
    )
    page = client.get("/pneumonia-check").get_data(as_text=True)
    assert "Adult sensitivity 91.0%; specificity 82.0%" in page
    assert "Child sensitivity 77.0%; specificity 68.0%" in page
    assert "false alarms" in page.lower() and "missed cases" in page.lower()


def test_experimental_result_shows_xray_and_heatmap(client, app, tmp_path, monkeypatch):
    app.config["UPLOAD_FOLDER"] = str(tmp_path)
    client.post("/register", data={"name":"Ada", "email":"images-experimental@example.com", "password":"correct1horse", "confirm_password":"correct1horse"})
    monkeypatch.setattr("app.imaging.pneumonia.load_artifacts", lambda *_: (object(), 0.4, {"sensitivity":0.91,"specificity":0.82}, {"sensitivity":0.77,"specificity":0.68}))
    monkeypatch.setattr("app.imaging.pneumonia.predict", lambda *_: 0.5)
    monkeypatch.setattr("app.imaging.cxr.grad_cam_overlay", lambda *_: np.zeros((512, 512, 3), dtype=np.uint8))
    payload = io.BytesIO()
    Image.new("L", (32, 32), 80).save(payload, format="PNG")
    response = client.post("/pneumonia-check", data={"name":"Pat", "patient_group":"adult", "confirm_frontal":"yes", "image":(io.BytesIO(payload.getvalue()), "frontal.png")}, content_type="multipart/form-data")
    page = response.get_data(as_text=True)
    assert "X-ray" in page
    assert "Pneumonia heatmap" in page
    assert "91.0%" in page and "82.0%" in page


def test_experimental_prediction_requires_single_output(monkeypatch):
    monkeypatch.setattr("app.imaging.pneumonia.model_input_from_gray", lambda gray: np.zeros((224, 224, 3)))
    class Model:
        def predict(self, _batch, verbose=0): return np.asarray([[0.72]])
    assert predict(Model(), np.zeros((512, 512), dtype=np.uint8)) == 0.72
    class BadModel:
        def predict(self, _batch, verbose=0): return np.asarray([[0.2, 0.8]])
    import pytest
    with pytest.raises(ValueError, match="one sigmoid"):
        predict(BadModel(), np.zeros((512, 512), dtype=np.uint8))
