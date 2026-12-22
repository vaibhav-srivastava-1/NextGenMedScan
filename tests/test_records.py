import io
from pathlib import Path

from PIL import Image
from sqlalchemy import select

from app.models import AuditEvent, Feedback, Patient, PneumoniaCheck, Report, Scan
from datetime import timedelta


PASSWORD = "correct1horse"


def _png() -> bytes:
    image = Image.new("L", (64, 64), 40)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _login(client, name="=SUM(A1:A2)", email="records@example.com"):
    client.post(
        "/register",
        data={"name": name, "email": email, "password": PASSWORD, "confirm_password": PASSWORD},
    )


def test_feedback_is_editable_once_per_user_and_owner_scoped(client, session, app, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path)
    _login(client)
    uploaded = client.post(
        "/analyse",
        data={"name": "Patient", "modality": "chest_xray", "confirm_scan_type": "yes", "image": (io.BytesIO(_png()), "scan.png")},
        content_type="multipart/form-data",
    )
    scan_id = int(uploaded.headers["Location"].rstrip("/").split("/")[-1])
    first = client.post(f"/result/{scan_id}/feedback", data={"choice": "disagree", "note": "first"})
    second = client.post(f"/result/{scan_id}/feedback", data={"choice": "agree", "note": "updated"})
    assert first.status_code == second.status_code == 302
    rows = session.scalars(select(Feedback)).all()
    assert len(rows) == 1
    assert rows[0].choice == "agree"
    assert rows[0].note == "updated"
    page = client.get(f"/result/{scan_id}").get_data(as_text=True)
    assert "updated" in page


def test_records_csv_is_owner_scoped_and_escapes_formula_text(client, session, app, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path)
    _login(client, name="=SUM(A1:A2)")
    client.post(
        "/analyse",
        data={"name": "=SUM(A1:A2)", "modality": "chest_xray", "confirm_scan_type": "yes", "image": (io.BytesIO(_png()), "scan.png")},
        content_type="multipart/form-data",
    )
    response = client.get("/records?export=csv")
    assert response.status_code == 200
    assert b"'=SUM(A1:A2)" in response.data
    assert response.mimetype == "text/csv"


def test_record_patient_modality_finding_and_date_filters(client, session, app, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path)
    _login(client, name="Filter owner", email="filter@example.com")
    uploads = []
    for modality, filename in (("chest_xray", "=1+1.png"), ("chest_xray", "second.png")):
        response = client.post(
            "/analyse",
            data={"name": "Alpha Patient", "modality": modality, "confirm_scan_type": "yes", "image": (io.BytesIO(_png()), filename)},
            content_type="multipart/form-data",
        )
        uploads.append(int(response.headers["Location"].rstrip("/").split("/")[-1]))
    first, second = (session.get(Scan, scan_id) for scan_id in uploads)
    first.created_at = first.created_at - timedelta(days=2)
    first.prediction.primary_finding = "Pneumonia"
    second.prediction.primary_finding = "Mass"
    session.commit()
    day = first.created_at.date().isoformat()
    page = client.get(f"/records?q=Alpha&modality=chest_xray&finding=Pneumonia&date_from={day}&date_to={day}").get_data(as_text=True)
    assert "=1+1.png" in page
    assert "mri.png" not in page

    excluded = client.get("/records?q=MissingPatient").get_data(as_text=True)
    assert "=1+1.png" not in excluded


def test_csv_export_obeys_filters_and_does_not_include_another_users_records(client, app, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path)
    _login(client, name="Owner", email="owner@example.com")
    client.post(
        "/analyse",
        data={"name": "Visible patient", "modality": "chest_xray", "confirm_scan_type": "yes", "image": (io.BytesIO(_png()), "visible.png")},
        content_type="multipart/form-data",
    )
    client.post("/logout")
    _login(client, name="Other", email="other@example.com")
    client.post(
        "/analyse",
        data={"name": "Private patient", "modality": "chest_xray", "confirm_scan_type": "yes", "image": (io.BytesIO(_png()), "private.png")},
        content_type="multipart/form-data",
    )
    csv_response = client.get("/records?modality=chest_xray&export=csv")
    assert b"private.png" in csv_response.data
    assert b"visible.png" not in csv_response.data


def test_delete_record_removes_linked_rows_and_files_but_keeps_patient_and_other_scan(client, session, app, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path / "uploads")
    app.config["REPORT_FOLDER"] = str(tmp_path / "reports")
    _login(client, name="Delete owner", email="delete-owner@example.com")
    upload = {"name": "Keep patient", "modality": "chest_xray", "confirm_scan_type": "yes", "image": (io.BytesIO(_png()), "scan.png")}
    first_response = client.post("/analyse", data=upload, content_type="multipart/form-data")
    first = session.get(Scan, int(first_response.headers["Location"].rstrip("/").split("/")[-1]))
    client.post("/analyse", data={**upload, "image": (io.BytesIO(_png()), "other.png")}, content_type="multipart/form-data")
    second_id = session.scalars(select(Scan).order_by(Scan.id.desc())).first().id
    stored = Path(first.storage_path)
    source = stored.with_name(f"{first.stored_name}.source.png")
    heatmap = stored.with_name(f"{first.stored_name}.gradcam.png")
    report_file = Path(app.config["REPORT_FOLDER"]) / "delete.pdf"
    for path in (stored, source, heatmap, report_file):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"keep until commit")
    first.prediction.gradcam_path = str(heatmap)
    session.add(Report(prediction=first.prediction, pdf_path=str(report_file)))
    session.add(Feedback(user_id=first.patient.user_id, scan_id=first.id, choice="agree"))
    session.add(PneumoniaCheck(scan_id=first.id, score=0.2, threshold=0.5, patient_group="adult", gradcam_path=str(heatmap)))
    audit = AuditEvent(user_id=first.patient.user_id, action="scan_download", detail=f"scan_id={first.id};kind=cleaned")
    session.add(audit)
    session.commit()
    patient_id = first.patient_id
    records_page = client.get("/records").get_data(as_text=True)
    assert "Delete" in records_page
    assert "Delete this record permanently? This cannot be undone." in records_page
    response = client.post(f"/records/{first.id}/delete", follow_redirects=True)
    assert response.status_code == 200
    assert session.get(Scan, first.id) is None
    assert session.get(Scan, second_id) is not None
    assert session.scalar(select(PneumoniaCheck).where(PneumoniaCheck.scan_id == first.id)) is None
    assert session.scalar(select(Feedback).where(Feedback.scan_id == first.id)) is None
    assert session.scalar(select(Report)) is None
    assert session.get(AuditEvent, audit.id) is not None
    assert str(first.id) not in (session.get(AuditEvent, audit.id).detail or "")
    assert session.get(Patient, patient_id) is not None
    assert all(not path.exists() for path in (stored, source, heatmap, report_file))


def test_records_actions_use_pixel_details_and_red_delete_buttons(client, app, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path)
    _login(client, email="record-buttons@example.com")
    client.post("/analyse", data={"name": "Buttons", "modality": "chest_xray", "confirm_scan_type": "yes", "image": (io.BytesIO(_png()), "buttons.png")}, content_type="multipart/form-data")
    page = client.get("/records").get_data(as_text=True)
    assert 'class="btn btn-sm btn-outline-primary"' in page
    assert 'class="btn btn-sm btn-danger"' in page
    assert ">Details</a>" in page
    assert ">Delete</button>" in page


def test_delete_requires_csrf_and_owner_access(client, session, app, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path)
    _login(client, email="delete-csrf@example.com")
    response = client.post("/analyse", data={"name": "Private", "modality": "chest_xray", "confirm_scan_type": "yes", "image": (io.BytesIO(_png()), "private.png")}, content_type="multipart/form-data")
    scan_id = int(response.headers["Location"].rstrip("/").split("/")[-1])
    app.config["WTF_CSRF_ENABLED"] = True
    blocked = client.post(f"/records/{scan_id}/delete")
    assert blocked.status_code == 400
    assert session.get(Scan, scan_id) is not None
    app.config["WTF_CSRF_ENABLED"] = False
    client.post("/logout")
    _login(client, email="not-owner@example.com")
    assert client.post(f"/records/{scan_id}/delete", data={"csrf_token": "anything"}).status_code == 404


def test_delete_database_failure_keeps_all_files(client, session, app, tmp_path, monkeypatch):
    app.config["UPLOAD_FOLDER"] = str(tmp_path)
    _login(client, email="delete-failure@example.com")
    response = client.post("/analyse", data={"name": "Failure", "modality": "chest_xray", "confirm_scan_type": "yes", "image": (io.BytesIO(_png()), "failure.png")}, content_type="multipart/form-data")
    scan_id = int(response.headers["Location"].rstrip("/").split("/")[-1])
    scan = session.get(Scan, scan_id)
    paths = [Path(scan.storage_path), Path(scan.storage_path).with_name(f"{scan.stored_name}.source.png")]
    for path in paths:
        path.write_bytes(b"must survive")
    original_commit = session.commit
    def fail_commit():
        raise RuntimeError("simulated database failure")
    monkeypatch.setattr(session, "commit", fail_commit)
    response = client.post(f"/records/{scan_id}/delete")
    assert response.status_code == 500
    assert session.get(Scan, scan_id) is not None
    assert all(path.exists() and path.read_bytes() == b"must survive" for path in paths)
    monkeypatch.setattr(session, "commit", original_commit)
