"""Accept a JPEG, PNG, or DICOM upload and store cleaned pixels only."""

from __future__ import annotations

import secrets
import logging
from datetime import date, datetime
from pathlib import Path

from flask import current_app
from sqlalchemy import select
from werkzeug.datastructures import FileStorage

from app.extensions import get_session
from app.imaging.preprocess import ImageRejected, clean_image, decode_raster, save_png
from app.models import Patient, Prediction, Scan, User
from app.scans.infer import apply_inference
from app.audit import record_audit

_PNG = b"\x89PNG\r\n\x1a\n"
_CONTENT_TYPES = {
    "jpeg": {"image/jpeg", "image/jpg", "image/pjpeg"},
    "png": {"image/png"},
    "dicom": {"application/dicom", "application/octet-stream"},
}


class UploadError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def detect_kind(data: bytes) -> str | None:
    if len(data) >= 3 and data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if data.startswith(_PNG):
        return "png"
    if len(data) >= 132 and data[128:132] == b"DICM":
        return "dicom"
    return None


def validate_upload(data: bytes, content_type: str | None) -> str:
    if not data:
        raise UploadError("Choose an image file.")
    limit = int(current_app.config["MAX_CONTENT_LENGTH"])
    if len(data) > limit:
        raise UploadError("The file is larger than 10 MB.", status=413)
    declared = (content_type or "").split(";", 1)[0].strip().lower()
    if not declared:
        raise UploadError("The browser did not send a file type.")
    kind = detect_kind(data)
    if kind is None:
        raise UploadError("Only JPEG, PNG, and DICOM files are accepted.")
    if declared not in _CONTENT_TYPES[kind]:
        raise UploadError("The file contents do not match the declared type.")
    return kind


def store_scan(user: User, form, file: FileStorage | None, *, run_inference: bool = True) -> Scan:
    if file is None or not file.filename:
        raise UploadError("Choose an image file.")
    data = file.read()
    kind = validate_upload(data, file.mimetype)
    modality = (form.get("modality") or "").strip()
    if kind != "dicom" and modality == "brain_mri":
        raise UploadError("Brain MRI uploads are no longer accepted.")
    if kind != "dicom" and modality != "chest_xray":
        raise UploadError("Select chest X-ray and confirm it is a chest X-ray.")
    if kind != "dicom" and form.get("confirm_scan_type") != "yes":
        raise UploadError("Confirm this image is the selected scan type.")
    if kind == "dicom":
        from pydicom import dcmread
        try:
            dataset = dcmread(__import__("io").BytesIO(data), stop_before_pixels=True)
        except Exception as exc:
            raise UploadError("The DICOM metadata could not be read.") from exc
        tag = str(getattr(dataset, "Modality", "")).strip().upper()
        if not tag:
            if modality == "brain_mri":
                raise UploadError("Brain MRI uploads are no longer accepted.")
            if modality != "chest_xray" or form.get("confirm_scan_type") != "yes":
                raise UploadError("DICOM Modality is missing. Select chest X-ray and confirm it.")
            tagged_type = modality
            tag = "CR"
        else:
            tagged_type = {"CR": "chest_xray", "DX": "chest_xray", "MR": "brain_mri"}.get(tag)
        if tagged_type is None:
            raise UploadError("DICOM Modality must be CR, DX, or MR.")
        if tagged_type == "brain_mri":
            raise UploadError("Brain MRI uploads are no longer accepted.")
        if modality not in {"", "auto"} and modality != tagged_type:
            raise UploadError("Selected scan type conflicts with the DICOM Modality tag.")
        modality = tagged_type
        body = str(getattr(dataset, "BodyPartExamined", "")).strip().upper()
        if body and ((tag in {"CR", "DX"} and body != "CHEST") or (tag == "MR" and body not in {"BRAIN", "HEAD"})):
            raise UploadError("DICOM BodyPartExamined does not match the selected scan type.")
    try:
        raster = decode_raster(data, kind)
        cleaned = clean_image(raster)
    except ImageRejected as exc:
        raise UploadError(str(exc)) from exc

    if modality != "chest_xray":
        raise UploadError("Choose chest X-ray.")
    patient = _patient_for(user, form)

    folder = Path(current_app.config["UPLOAD_FOLDER"])
    folder.mkdir(parents=True, exist_ok=True)
    stored_name = secrets.token_hex(16)
    source_path = folder / f"{stored_name}.source.png"
    cleaned_path = folder / f"{stored_name}.cleaned.png"
    save_png(raster, source_path)
    save_png(cleaned, cleaned_path)

    scan = Scan(
        patient=patient,
        modality=modality,
        original_filename=_safe_filename(file.filename),
        stored_name=stored_name,
        mime_type={"jpeg": "image/jpeg", "png": "image/png", "dicom": "application/dicom"}[kind],
        byte_size=len(data),
        storage_path=str(cleaned_path),
    )
    scan.prediction = Prediction(model_status="not_loaded")
    if run_inference:
        apply_inference(scan, cleaned)
    session = get_session()
    session.add(scan)
    logging.getLogger("medscan.audit").info("upload user_id=%s scan_id=pending modality=%s", user.id, modality)
    try:
        session.commit()
    except Exception:
        session.rollback()
        source_path.unlink(missing_ok=True)
        cleaned_path.unlink(missing_ok=True)
        gradcam = scan.prediction.gradcam_path if scan.prediction is not None else None
        if gradcam:
            Path(gradcam).unlink(missing_ok=True)
        raise
    logging.getLogger("medscan.audit").info("upload_completed user_id=%s scan_id=%s modality=%s", user.id, scan.id, modality)
    record_audit("upload", user.id, f"scan_id={scan.id};modality={modality}")
    return scan


def source_path_for(scan: Scan) -> Path:
    return Path(scan.storage_path).with_name(f"{scan.stored_name}.source.png")


def _patient_for(user: User, form) -> Patient:
    session = get_session()
    raw_id = (form.get("patient_id") or "").strip()
    if raw_id:
        try:
            patient_id = int(raw_id)
        except ValueError as exc:
            raise UploadError("Choose a patient from your records.") from exc
        patient = session.get(Patient, patient_id)
        if patient is None or patient.user_id != user.id:
            raise UploadError("Choose a patient from your records.")
        return patient
    name = (form.get("name") or "").strip()
    if not name:
        raise UploadError("Enter a patient name or choose an existing patient.")
    if len(name) > 120:
        raise UploadError("Patient name must be 120 characters or fewer.")
    external_id = (form.get("external_id") or "").strip() or None
    if external_id and len(external_id) > 64:
        raise UploadError("Patient id must be 64 characters or fewer.")
    sex = (form.get("sex") or "").strip() or None
    if sex and len(sex) > 16:
        raise UploadError("Sex must be 16 characters or fewer.")
    dob = _parse_dob(form.get("date_of_birth"))
    patient = Patient(
        user_id=user.id,
        name=name,
        external_id=external_id,
        sex=sex,
        date_of_birth=dob,
    )
    session.add(patient)
    return patient


def _parse_dob(value: str | None) -> date | None:
    text = (value or "").strip()
    if not text:
        return None
    try:
        parsed = date.fromisoformat(text)
    except ValueError as exc:
        raise UploadError("Date of birth must be YYYY-MM-DD.") from exc
    if parsed > datetime.now().date():
        raise UploadError("Date of birth cannot be in the future.")
    return parsed


def _safe_filename(filename: str) -> str:
    name = Path(filename).name.replace("\x00", "") or "upload"
    return name[:255]


def patients_for(user: User) -> list[Patient]:
    session = get_session()
    return list(
        session.scalars(
            select(Patient).where(Patient.user_id == user.id).order_by(Patient.created_at.desc())
        )
    )
