import json
from pathlib import Path
import numpy as np

from flask import Blueprint, abort, current_app, redirect, render_template, request, send_file, url_for
from flask_login import current_user, login_required
from sqlalchemy import select

from app.extensions import get_session
from app.imaging.calibration import load_calibration, reliability_svg
from app.models import Feedback, PneumoniaCheck, Scan
from app.audit import record_audit
from app.scans.uploads import UploadError, patients_for, source_path_for, store_scan
from app.severity import describe_severity

scans_bp = Blueprint("scans", __name__)


@scans_bp.route("/pneumonia-check", methods=["GET", "POST"])
@login_required
def pneumonia_check():
    from app.imaging.pneumonia import load_artifacts, predict
    from app.scans.uploads import UploadError, store_scan
    artifacts = load_artifacts(current_app.config["PNEUMONIA_MODEL_PATH"], current_app.config["PNEUMONIA_METRICS_PATH"])
    patients = patients_for(current_user)
    patient_details = _patient_details(patients)
    if request.method == "GET":
        return render_template("scans/pneumonia.html", patients=patients, patient_details=patient_details, form={}, error=None, result=None, metrics=artifacts[2:] if artifacts else None, loaded=artifacts is not None)
    try:
        if request.form.get("confirm_frontal") != "yes" or request.form.get("patient_group") not in {"adult", "child"}:
            raise UploadError("Confirm this is a frontal chest X-ray and select adult or child.")
        scan = store_scan(current_user, {**request.form, "modality": "chest_xray", "confirm_scan_type": "yes"}, request.files.get("image"), run_inference=False)
    except UploadError as exc:
        return render_template("scans/pneumonia.html", patients=patients, patient_details=patient_details, form=request.form, error=str(exc), result=None, metrics=artifacts[2:] if artifacts else None, loaded=artifacts is not None), exc.status
    if artifacts is None:
        return render_template("scans/pneumonia.html", patients=patients, patient_details=patient_details, form=request.form, error=None, result="Model not loaded", metrics=None, loaded=False)
    model, threshold, adult, child = artifacts
    gray = np.asarray(__import__("PIL").Image.open(scan.storage_path).convert("L"), dtype=np.uint8)
    score = predict(model, gray)
    cam_path = Path(scan.storage_path).with_name(f"{scan.stored_name}.pneumonia.gradcam.png")
    try:
        from app.imaging.cxr import grad_cam_overlay
        from PIL import Image
        Image.fromarray(grad_cam_overlay(model, gray), mode="RGB").save(cam_path, format="PNG")
    except Exception:
        cam_path = None
    check = PneumoniaCheck(scan_id=scan.id, score=score, threshold=threshold, patient_group=request.form["patient_group"], gradcam_path=str(cam_path) if cam_path else None)
    get_session().add(check)
    get_session().commit()
    return render_template("scans/pneumonia.html", patients=patients, patient_details=patient_details, form=request.form, error=None, result={"label": "Signs of pneumonia" if score >= threshold else "No pneumonia signs detected", "score": score, "scan": scan, "pneumonia_check": check}, metrics=(adult, child), loaded=True)


@scans_bp.route("/analyse", methods=["GET", "POST"])
@login_required
def analyse():
    patients = patients_for(current_user)
    patient_details = _patient_details(patients)
    if request.method == "GET":
        return render_template(
            "scans/analyse.html",
            patients=patients,
            patient_details=patient_details,
            error=None,
            form={},
        )
    try:
        scan = store_scan(current_user, request.form, request.files.get("image"))
    except UploadError as exc:
        return render_template(
            "scans/analyse.html",
            patients=patients,
            patient_details=patient_details,
            error=str(exc),
            form=request.form,
        ), exc.status
    return redirect(url_for("scans.result", scan_id=scan.id))


def _patient_details(patients) -> dict[str, dict[str, str | None]]:
    session = get_session()
    details = {}
    for patient in patients:
        group = session.scalar(
            select(PneumoniaCheck.patient_group)
            .join(Scan, PneumoniaCheck.scan_id == Scan.id)
            .where(Scan.patient_id == patient.id)
            .order_by(Scan.created_at.desc())
            .limit(1)
        )
        details[str(patient.id)] = {
            "name": patient.name,
            "external_id": patient.external_id or "",
            "sex": patient.sex or "",
            "date_of_birth": patient.date_of_birth.isoformat() if patient.date_of_birth else "",
            "patient_group": group or "",
        }
    return details


@scans_bp.get("/result")
@login_required
def result_empty():
    return render_template(
        "scans/result.html",
        scan=None,
        ranked=[],
        severity_text=None,
        calibration=None,
    )


@scans_bp.get("/result/<int:scan_id>")
@login_required
def result(scan_id: int):
    scan = _owned_scan(scan_id)
    ranked = []
    severity_text = None
    prediction = scan.prediction
    feedback = get_session().scalar(
        select(Feedback).where(Feedback.user_id == current_user.id, Feedback.scan_id == scan.id)
    )
    pneumonia_check = get_session().scalar(select(PneumoniaCheck).where(PneumoniaCheck.scan_id == scan.id))
    if prediction is not None and prediction.ranked_findings:
        ranked = json.loads(prediction.ranked_findings)
    if prediction is not None and prediction.severity:
        severity_text = describe_severity(prediction.severity)
    return render_template(
        "scans/result.html",
        scan=scan,
        ranked=ranked,
        severity_text=severity_text,
        calibration=_calibration_view(scan),
        uncertainty_threshold=current_app.config["UNCERTAINTY_THRESHOLD"],
        feedback=feedback,
        pneumonia_check=pneumonia_check,
    )


@scans_bp.get("/scans/<int:scan_id>/cleaned")
@login_required
def cleaned_image(scan_id: int):
    scan = _owned_scan(scan_id)
    path = Path(scan.storage_path)
    if not path.is_file():
        abort(404)
    record_audit("scan_download", current_user.id, f"scan_id={scan.id};kind=cleaned")
    return send_file(path, mimetype="image/png")


@scans_bp.get("/scans/<int:scan_id>/source")
@login_required
def source_image(scan_id: int):
    scan = _owned_scan(scan_id)
    path = source_path_for(scan)
    if not path.is_file():
        abort(404)
    record_audit("scan_download", current_user.id, f"scan_id={scan.id};kind=source")
    return send_file(path, mimetype="image/png")


@scans_bp.get("/scans/<int:scan_id>/gradcam")
@login_required
def gradcam_image(scan_id: int):
    scan = _owned_scan(scan_id)
    prediction = scan.prediction
    if prediction is None or not prediction.gradcam_path:
        abort(404)
    path = Path(prediction.gradcam_path)
    if not path.is_file():
        abort(404)
    record_audit("scan_download", current_user.id, f"scan_id={scan.id};kind=gradcam")
    return send_file(path, mimetype="image/png")


@scans_bp.get("/scans/<int:scan_id>/pneumonia-gradcam")
@login_required
def pneumonia_gradcam(scan_id: int):
    scan = _owned_scan(scan_id)
    check = get_session().scalar(select(PneumoniaCheck).where(PneumoniaCheck.scan_id == scan.id))
    if check is None or not check.gradcam_path or not Path(check.gradcam_path).is_file():
        abort(404)
    return send_file(check.gradcam_path, mimetype="image/png")


@scans_bp.post("/result/<int:scan_id>/feedback")
@login_required
def feedback(scan_id: int):
    scan = _owned_scan(scan_id)
    choice = request.form.get("choice", "")
    if choice not in {"agree", "disagree"}:
        abort(400)
    note = request.form.get("note", "").strip()[:1000] or None
    session = get_session()
    existing = session.scalar(select(Feedback).where(Feedback.user_id == current_user.id, Feedback.scan_id == scan.id))
    if existing is None:
        existing = Feedback(user_id=current_user.id, scan_id=scan.id, choice=choice, note=note)
        session.add(existing)
    else:
        existing.choice, existing.note = choice, note
    session.commit()
    return redirect(url_for("scans.result", scan_id=scan.id))


def _calibration_view(scan: Scan) -> dict:
    key = "CALIBRATION_CXR_PATH" if scan.modality == "chest_xray" else "CALIBRATION_MRI_PATH"
    loaded = load_calibration(current_app.config[key])
    prediction = scan.prediction
    scaled = bool(loaded and prediction is not None and prediction.calibrated)
    bins = loaded["bins"] if scaled else []
    return {
        "show_diagram": bool(bins),
        "temperature": loaded["temperature"] if scaled else None,
        "svg": reliability_svg(bins) if bins else "",
    }


def _owned_scan(scan_id: int) -> Scan:
    scan = get_session().get(Scan, scan_id)
    if scan is None or scan.patient.user_id != current_user.id:
        abort(404)
    return scan
