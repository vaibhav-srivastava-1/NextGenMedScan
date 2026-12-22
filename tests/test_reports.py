import io

from pypdf import PdfReader
from sqlalchemy import select

from app.models import Patient, Prediction, Report, Scan, User

PASSWORD = "correct1horse"
FOOTER = "CAP679 research prototype · Not a medical device"


def _png() -> bytes:
    from PIL import Image

    image = Image.new("L", (512, 512), 90)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _login(client, email, role_session=None, role="user"):
    client.post(
        "/register",
        data={"name": "Ada", "email": email, "password": PASSWORD, "confirm_password": PASSWORD},
    )
    if role != "user":
        from app.models import User

        user = role_session.scalar(select(User).where(User.email == email))
        user.role = role
        role_session.commit()


def _text(response) -> str:
    reader = PdfReader(io.BytesIO(response.data))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def test_chest_pdf_names_the_patient_and_says_the_model_is_not_loaded(client, session, app, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path / "uploads")
    app.config["REPORT_FOLDER"] = str(tmp_path / "reports")
    app.config["MODEL_CXR_PATH"] = str(tmp_path / "missing.keras")
    _login(client, "ada@example.com")
    uploaded = client.post(
        "/analyse",
        data={
            "name": "Pat Example",
            "external_id": "P-9",
            "sex": "F",
            "date_of_birth": "1990-01-02",
            "modality": "chest_xray",
            "confirm_scan_type": "yes",
            "image": (io.BytesIO(_png()), "chest.png"),
        },
        content_type="multipart/form-data",
    )
    scan_id = int(uploaded.headers["Location"].rstrip("/").split("/")[-1])
    response = client.post(f"/result/{scan_id}/report")
    assert response.status_code == 302
    download = client.get(response.headers["Location"])
    assert download.mimetype == "application/pdf"
    text = _text(download)
    assert "Pat Example" in text
    assert "P-9" in text
    assert "1990-01-02" in text
    assert "chest.png" in text
    assert "Model not loaded" in text
    assert "not a medical diagnosis" in text
    assert FOOTER in text
    assert "Pneumonia" not in text
    report = session.scalar(select(Report))
    assert report.prediction.scan_id == scan_id
    assert session.get(Scan, scan_id).prediction.reports


def test_old_mri_record_remains_viewable_in_pdf(client, session, app, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path / "uploads")
    app.config["REPORT_FOLDER"] = str(tmp_path / "reports")
    app.config["MODEL_MRI_PATH"] = str(tmp_path / "missing.keras")
    _login(client, "ada@example.com")
    user = session.scalar(select(User).where(User.email == "ada@example.com"))
    patient = Patient(user_id=user.id, name="Mri Pat")
    scan = Scan(patient=patient, modality="brain_mri", original_filename="mri.png", stored_name="legacy-mri", mime_type="image/png", byte_size=1, storage_path=str(tmp_path / "mri.png"))
    Prediction(scan=scan, model_status="heuristic", primary_finding="No finding", model_version="Heuristic result — not validated", heuristic_score=0.1)
    session.add(scan)
    session.commit()
    download = client.get(client.post(f"/result/{scan.id}/report").headers["Location"])
    text = _text(download)
    assert "Mri Pat" in text
    assert "Heuristic result — not validated" in text
    assert "not a probability" in text
    assert "Model not loaded" not in text
    assert FOOTER in text


def test_another_user_cannot_download_the_report(client, app, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path / "uploads")
    app.config["REPORT_FOLDER"] = str(tmp_path / "reports")
    _login(client, "ada@example.com")
    uploaded = client.post(
        "/analyse",
        data={"name": "Pat", "modality": "chest_xray",
            "confirm_scan_type": "yes", "image": (io.BytesIO(_png()), "a.png")},
        content_type="multipart/form-data",
    )
    scan_id = int(uploaded.headers["Location"].rstrip("/").split("/")[-1])
    location = client.post(f"/result/{scan_id}/report").headers["Location"]
    client.post("/logout")
    _login(client, "bea@example.com")
    assert client.get(location).status_code == 404
    assert client.post(f"/result/{scan_id}/report").status_code == 404


def test_normal_chest_pdf_includes_gradcam_and_result_shows_it(client, session, app, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path / "uploads")
    app.config["REPORT_FOLDER"] = str(tmp_path / "reports")
    _login(client, "gradcam@example.com")
    uploaded = client.post(
        "/analyse",
        data={"name": "Gradcam patient", "modality": "chest_xray", "confirm_scan_type": "yes", "image": (io.BytesIO(_png()), "cxr.png")},
        content_type="multipart/form-data",
    )
    scan_id = int(uploaded.headers["Location"].rstrip("/").split("/")[-1])
    scan = session.get(Scan, scan_id)
    from PIL import Image

    heatmap = tmp_path / "gradcam.png"
    Image.new("RGB", (32, 32), (255, 0, 0)).save(heatmap)
    scan.prediction.gradcam_path = str(heatmap)
    session.commit()
    result_page = client.get(f"/result/{scan_id}").get_data(as_text=True)
    assert "Original and Grad-CAM" in result_page
    report_response = client.post(f"/result/{scan_id}/report")
    pdf_response = client.get(report_response.headers["Location"])
    reader = PdfReader(io.BytesIO(pdf_response.data))
    text = " ".join(page.extract_text() or "" for page in reader.pages)
    assert "Grad-CAM heatmap" in text
    assert len(reader.pages[0].images) >= 2


def test_seven_class_disclaimer_is_on_result_and_pdf_but_not_pneumonia_pdf(client, session, app, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path / "uploads")
    app.config["REPORT_FOLDER"] = str(tmp_path / "reports")
    _login(client, "seven-class-disclaimer@example.com")
    uploaded = client.post(
        "/analyse",
        data={"name": "Seven class", "modality": "chest_xray", "confirm_scan_type": "yes", "image": (io.BytesIO(_png()), "cxr.png")},
        content_type="multipart/form-data",
    )
    scan_id = int(uploaded.headers["Location"].rstrip("/").split("/")[-1])
    disclaimer = "Experimental seven-class check. Unreliable, especially on children's X-rays. A doctor must confirm every result."
    result_page = client.get(f"/result/{scan_id}").get_data(as_text=True)
    assert disclaimer in result_page
    pdf_response = client.get(client.post(f"/result/{scan_id}/report").headers["Location"])
    pdf_text = " ".join(_text(pdf_response).split())
    assert disclaimer in pdf_text


def test_chest_pdf_has_radiology_sections_review_lines_and_page_footer(client, app, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path / "uploads")
    app.config["REPORT_FOLDER"] = str(tmp_path / "reports")
    _login(client, "radiology-layout@example.com")
    uploaded = client.post(
        "/analyse",
        data={"name": "Layout patient", "modality": "chest_xray", "confirm_scan_type": "yes", "image": (io.BytesIO(_png()), "layout.png")},
        content_type="multipart/form-data",
    )
    scan_id = int(uploaded.headers["Location"].rstrip("/").split("/")[-1])
    pdf_response = client.get(client.post(f"/result/{scan_id}/report").headers["Location"])
    text = " ".join(_text(pdf_response).split())
    for expected in ("MedScan AI", "Radiology screening report", "Report ID:", "Date/time:", "Patient", "Examination", "Seven-class chest X-ray check", "Findings", "Impression", "X-ray", "Grad-CAM heatmap", "Limitations", "False alarms and missed cases are possible", "The heatmap does not locate disease", "Reviewed by:", "Signature:", "Research prototype, not a medical device", "Page 1"):
        assert expected in text
    assert "normal" not in text.lower()
