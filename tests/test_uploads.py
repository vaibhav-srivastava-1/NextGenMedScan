import io

from PIL import Image
from sqlalchemy import select

from app.models import Patient, PneumoniaCheck, Prediction, Scan, User

PASSWORD = "correct1horse"


def _login(client, email="ada@example.com"):
    client.post(
        "/register",
        data={"name": "Ada", "email": email, "password": PASSWORD, "confirm_password": PASSWORD},
    )


def _png(width=80, height=30) -> bytes:
    image = Image.new("L", (width, height), 20)
    for x in range(width // 2, width):
        for y in range(height):
            image.putpixel((x, y), 200)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _jpeg_with_exif() -> bytes:
    image = Image.new("RGB", (60, 40), (10, 10, 10))
    exif = Image.Exif()
    exif[0x010F] = "SecretCamera"
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    return buffer.getvalue()


def _dicom(modality=None, body=None) -> bytes:
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = generate_uid()
    ds = Dataset()
    ds.file_meta = meta
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    if modality: ds.Modality = modality
    if body: ds.BodyPartExamined = body
    ds.Rows = ds.Columns = 8
    ds.BitsAllocated = ds.BitsStored = 8
    ds.HighBit = 7
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelRepresentation = 0
    ds.PixelData = bytes(range(64))
    buffer = io.BytesIO()
    ds.save_as(buffer, write_like_original=False)
    return buffer.getvalue()


def test_dicom_modality_auto_detection_and_rejection_rules(client, app, session, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path)
    _login(client)
    good = client.post("/analyse", data={"name":"Pat", "modality":"auto", "image":(io.BytesIO(_dicom("DX", "CHEST")),"x.dcm","application/dicom")}, content_type="multipart/form-data")
    assert good.status_code == 302
    scan = session.scalar(select(Scan))
    assert scan.modality == "chest_xray"
    cases = [(_dicom("OT"), "auto", "Modality must be"), (_dicom("CR", "ARM"), "auto", "BodyPartExamined"), (_dicom("MR", "CHEST"), "auto", "Brain MRI uploads"), (_dicom("MR"), "chest_xray", "Brain MRI uploads"), (_dicom(None), "auto", "Modality is missing")]
    for payload, selected, message in cases:
        response = client.post("/analyse", data={"name":"Rejected", "modality":selected, "image":(io.BytesIO(payload),"bad.dcm","application/dicom")}, content_type="multipart/form-data")
        assert response.status_code == 400
        assert message.encode() in response.data
    assert session.scalar(select(Scan).where(Scan.original_filename == "bad.dcm")) is None


def test_dicom_without_modality_rejects_mri_selection(client, app, session, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path)
    _login(client)
    response = client.post(
        "/analyse",
        data={
            "name": "Confirmed patient",
            "modality": "brain_mri",
            "confirm_scan_type": "yes",
            "image": (io.BytesIO(_dicom(None, "BRAIN")), "confirmed.dcm", "application/dicom"),
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert b"Brain MRI uploads are no longer accepted" in response.data
    assert session.scalar(select(Scan).where(Scan.original_filename == "confirmed.dcm")) is None


def test_png_upload_cleans_and_does_not_invent_a_finding(client, session, app, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path)
    _login(client)
    response = client.post(
        "/analyse",
        data={
            "name": "Pat Example",
            "external_id": "P-9",
            "sex": "F",
            "date_of_birth": "1990-01-02",
            "modality": "chest_xray",
            "confirm_scan_type": "yes",
            "image": (io.BytesIO(_png(400, 100)), "chest.png"),
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    page = response.get_data(as_text=True)
    assert response.status_code == 200
    assert "Model not loaded" in page
    assert "Pat Example" in page
    assert "Finding: Pneumonia" not in page
    assert "0." not in page
    patient = session.scalar(select(Patient).where(Patient.name == "Pat Example"))
    scan = session.scalar(select(Scan).where(Scan.patient_id == patient.id))
    prediction = session.scalar(select(Prediction).where(Prediction.scan_id == scan.id))
    assert patient.external_id == "P-9"
    assert patient.date_of_birth.isoformat() == "1990-01-02"
    assert scan.original_filename == "chest.png"
    assert scan.stored_name != "chest.png"
    assert len(scan.stored_name) == 32
    assert scan.mime_type == "image/png"
    assert prediction.model_status == "not_loaded"
    assert prediction.primary_finding is None
    assert prediction.confidence is None
    saved = (tmp_path / f"{scan.stored_name}.cleaned.png").read_bytes()
    cleaned = Image.open(io.BytesIO(saved))
    assert cleaned.size == (512, 512)
    assert cleaned.mode == "L"
    assert cleaned.getexif() == {}
    image = client.get(f"/scans/{scan.id}/cleaned")
    assert image.status_code == 200
    assert image.mimetype == "image/png"
    records = client.get("/records")
    assert b"Pat Example" in records.data
    assert b"chest.png" in records.data


def test_rejects_mismatched_type_gif_and_missing_patient(client, app, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path)
    _login(client)
    gif = b"GIF89a" + b"\x00" * 20
    mismatched = client.post(
        "/analyse",
        data={"name": "Pat", "modality": "chest_xray",
            "confirm_scan_type": "yes", "image": (io.BytesIO(_png()), "x.png")},
        content_type="multipart/form-data",
        headers={"Content-Type": "multipart/form-data"},
    )
    # Werkzeug sets the part type from the filename. Force a bad part below.
    bad = client.post(
        "/analyse",
        data={
            "name": "Pat",
            "modality": "chest_xray",
            "confirm_scan_type": "yes",
            "image": (io.BytesIO(gif), "anim.gif", "image/gif"),
        },
        content_type="multipart/form-data",
    )
    assert bad.status_code == 400
    assert b"Only JPEG, PNG, and DICOM" in bad.data
    unnamed = client.post(
        "/analyse",
        data={"modality": "chest_xray",
            "confirm_scan_type": "yes", "image": (io.BytesIO(_png()), "x.png")},
        content_type="multipart/form-data",
    )
    assert unnamed.status_code == 400
    assert b"patient name" in unnamed.data
    assert mismatched.status_code == 302


def test_declared_type_must_match_bytes(client, app, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path)
    _login(client)
    response = client.post(
        "/analyse",
        data={
            "name": "Pat",
            "modality": "chest_xray",
            "confirm_scan_type": "yes",
            "image": (io.BytesIO(_png()), "photo.jpg", "image/jpeg"),
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert b"do not match" in response.data


def test_jpeg_exif_is_not_stored(client, session, app, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path)
    _login(client)
    raw = _jpeg_with_exif()
    assert b"SecretCamera" in raw
    response = client.post(
        "/analyse",
        data={
            "name": "Cam",
            "modality": "chest_xray",
            "confirm_scan_type": "yes",
            "image": (io.BytesIO(raw), "cam.jpg", "image/jpeg"),
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 302
    scan = session.scalar(select(Scan))
    stored = list(tmp_path.iterdir())
    assert stored
    for path in stored:
        assert b"SecretCamera" not in path.read_bytes()
    assert scan.mime_type == "image/jpeg"


def test_other_user_cannot_open_the_scan(client, session, app, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path)
    _login(client, "ada@example.com")
    client.post(
        "/analyse",
        data={"name": "Pat", "modality": "chest_xray",
            "confirm_scan_type": "yes", "image": (io.BytesIO(_png()), "a.png")},
        content_type="multipart/form-data",
    )
    scan = session.scalar(select(Scan))
    client.post("/logout")
    _login(client, "bea@example.com")
    assert client.get(f"/result/{scan.id}").status_code == 404
    assert client.get(f"/scans/{scan.id}/cleaned").status_code == 404
    records = client.get("/records")
    assert b"Pat" not in records.data


def test_existing_patient_is_reused(client, session, app, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path)
    _login(client)
    client.post(
        "/analyse",
        data={"name": "Pat", "modality": "chest_xray",
            "confirm_scan_type": "yes", "image": (io.BytesIO(_png()), "a.png")},
        content_type="multipart/form-data",
    )
    patient = session.scalar(select(Patient))
    client.post(
        "/analyse",
        data={
            "patient_id": str(patient.id),
            "modality": "brain_mri",
            "confirm_scan_type": "yes",
            "image": (io.BytesIO(_png()), "b.png"),
        },
        content_type="multipart/form-data",
    )
    assert len(session.scalars(select(Patient)).all()) == 1
    assert len(session.scalars(select(Scan)).all()) == 1


def test_oversize_upload_is_rejected(client, app, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path)
    _login(client)
    payload = _png() + b"\x00" * (10 * 1024 * 1024)
    response = client.post(
        "/analyse",
        data={
            "name": "Pat",
            "modality": "chest_xray",
            "confirm_scan_type": "yes",
            "image": (io.BytesIO(payload), "big.png"),
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 413
    assert b"10 MB" in response.data


def test_cannot_attach_another_users_patient(client, session, app, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path)
    _login(client, "ada@example.com")
    client.post(
        "/analyse",
        data={"name": "Ada Patient", "modality": "chest_xray",
            "confirm_scan_type": "yes", "image": (io.BytesIO(_png()), "a.png")},
        content_type="multipart/form-data",
    )
    patient = session.scalar(select(Patient))
    client.post("/logout")
    _login(client, "bea@example.com")
    stolen = client.post(
        "/analyse",
        data={
            "patient_id": str(patient.id),
            "modality": "chest_xray",
            "confirm_scan_type": "yes",
            "image": (io.BytesIO(_png()), "b.png"),
        },
        content_type="multipart/form-data",
    )
    assert stolen.status_code == 400
    assert b"your records" in stolen.data
    assert session.get(User, patient.user_id).email == "ada@example.com"


def test_analyse_page_exposes_only_owned_patient_details_for_autofill(client, app, session, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path)
    _login(client, "owner@example.com")
    client.post(
        "/analyse",
        data={"name": "Saved Patient", "sex": "F", "date_of_birth": "1988-04-03", "modality": "chest_xray", "confirm_scan_type": "yes", "image": (io.BytesIO(_png()), "saved.png")},
        content_type="multipart/form-data",
    )
    owner_page = client.get("/analyse").get_data(as_text=True)
    assert "Saved Patient" in owner_page
    assert "1988-04-03" in owner_page
    assert 'document.getElementById(\'name\').value = patient.name || \'\'' in owner_page
    client.post("/logout")
    _login(client, "other@example.com")
    other_page = client.get("/analyse").get_data(as_text=True)
    assert "Saved Patient" not in other_page


def test_pneumonia_page_exposes_saved_patient_group_and_clear_logic(client, app, session, tmp_path):
    app.config["UPLOAD_FOLDER"] = str(tmp_path)
    app.config["PNEUMONIA_MODEL_PATH"] = str(tmp_path / "missing.keras")
    app.config["PNEUMONIA_METRICS_PATH"] = str(tmp_path / "missing.json")
    _login(client, "pneumonia-owner@example.com")
    client.post(
        "/analyse",
        data={"name": "Pneumonia Patient", "sex": "M", "date_of_birth": "2012-05-06", "modality": "chest_xray", "confirm_scan_type": "yes", "image": (io.BytesIO(_png()), "saved.png")},
        content_type="multipart/form-data",
    )
    scan = session.scalar(select(Scan))
    session.add(PneumoniaCheck(scan_id=scan.id, score=0.2, threshold=0.5, patient_group="child"))
    session.commit()
    page = client.get("/pneumonia-check").get_data(as_text=True)
    assert "Pneumonia Patient" in page
    assert "2012-05-06" in page
    assert '"patient_group": "child"' in page
    assert "patient.name || ''" in page
    assert "patient.patient_group || ''" in page
