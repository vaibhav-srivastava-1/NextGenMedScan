import csv
import io
from pathlib import Path
from datetime import date, datetime, time, timedelta

from flask import Blueprint, abort, current_app, redirect, render_template, request, Response, url_for
from flask_login import current_user, login_required
from sqlalchemy import select
from app.extensions import get_session
from app.models import AuditEvent, Feedback, Patient, PneumoniaCheck, Scan

from app.scans.uploads import patients_for, source_path_for

records_bp = Blueprint("records", __name__)


@records_bp.get("/records")
@login_required
def index():
    q = request.args.get("q", "").strip()
    modality = request.args.get("modality", "")
    finding = request.args.get("finding", "").strip()
    date_from = request.args.get("date_from", "")
    date_to = request.args.get("date_to", "")
    stmt = select(Scan).join(Patient).where(Patient.user_id == current_user.id)
    if q:
        stmt = stmt.where(Patient.name.ilike(f"%{q}%"))
    if modality in {"chest_xray", "brain_mri"}:
        stmt = stmt.where(Scan.modality == modality)
    if finding:
        stmt = stmt.where(Scan.prediction.has(Scan.prediction.property.mapper.class_.primary_finding.ilike(f"%{finding}%")))
    if date_from:
        stmt = stmt.where(Scan.created_at >= datetime.combine(date.fromisoformat(date_from), time.min))
    if date_to:
        stmt = stmt.where(Scan.created_at < datetime.combine(date.fromisoformat(date_to) + timedelta(days=1), time.min))
    scans = list(get_session().scalars(stmt.order_by(Scan.created_at.desc())))
    pneumonia_checks = {
        item.scan_id: item
        for item in get_session().scalars(
            select(PneumoniaCheck).where(PneumoniaCheck.scan_id.in_([scan.id for scan in scans]))
        )
    } if scans else {}
    if request.args.get("export") == "csv":
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["patient", "date", "modality", "finding", "confidence", "filename"])
        for scan in scans:
            values = [scan.patient.name, scan.created_at.isoformat(), scan.modality, scan.prediction.primary_finding or "", scan.prediction.confidence if scan.prediction.confidence is not None else "", scan.original_filename]
            writer.writerow([("'" + str(v)) if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v for v in values])
        return Response(output.getvalue(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=records.csv"})
    return render_template("records/index.html", patients=patients_for(current_user), filtered_scans=scans, pneumonia_checks=pneumonia_checks, q=q, modality=modality, finding=finding)


@records_bp.post("/records/<int:scan_id>/delete")
@login_required
def delete(scan_id: int):
    session = get_session()
    scan = session.scalar(
        select(Scan).join(Patient).where(Scan.id == scan_id, Patient.user_id == current_user.id)
    )
    if scan is None:
        abort(404)

    paths = [Path(scan.storage_path), source_path_for(scan)]
    prediction = scan.prediction
    if prediction is not None:
        if prediction.gradcam_path:
            paths.append(Path(prediction.gradcam_path))
        paths.extend(Path(report.pdf_path) for report in prediction.reports)
    pneumonia_check = session.scalar(select(PneumoniaCheck).where(PneumoniaCheck.scan_id == scan.id))
    if pneumonia_check is not None and pneumonia_check.gradcam_path:
        paths.append(Path(pneumonia_check.gradcam_path))

    try:
        for event in session.scalars(select(AuditEvent).where(AuditEvent.detail.like(f"%scan_id={scan.id}%"))):
            event.detail = event.detail.replace(f"scan_id={scan.id}", "scan_id=deleted")
        if pneumonia_check is not None:
            session.delete(pneumonia_check)
        for feedback in session.scalars(select(Feedback).where(Feedback.scan_id == scan.id)):
            session.delete(feedback)
        if prediction is not None:
            for report in list(prediction.reports):
                session.delete(report)
            session.delete(prediction)
        session.delete(scan)
        session.commit()
    except Exception:
        session.rollback()
        current_app.logger.exception("Could not delete scan %s", scan_id)
        abort(500)

    for path in {path for path in paths}:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            current_app.logger.warning("Could not remove deleted scan file %s", path, exc_info=True)
    return redirect(url_for("records.index"))
