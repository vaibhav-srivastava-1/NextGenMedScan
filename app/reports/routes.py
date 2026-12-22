import secrets
from datetime import datetime, timezone
from pathlib import Path

from flask import Blueprint, abort, current_app, redirect, send_file, url_for
from flask_login import current_user, login_required

from app.extensions import get_session
from app.models import Report, Scan
from app.reports.pdf import build_pdf
from app.audit import record_audit

reports_bp = Blueprint("reports", __name__)


@reports_bp.post("/result/<int:scan_id>/report")
@login_required
def create(scan_id: int):
    scan = _owned_scan(scan_id)
    if scan.prediction is None:
        abort(404)
    folder = Path(current_app.config["REPORT_FOLDER"])
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{secrets.token_hex(16)}.pdf"
    report = Report(prediction=scan.prediction, pdf_path=str(path))
    session = get_session()
    session.add(report)
    session.flush()
    build_pdf(scan, path, current_app.config["FOOTER_TEXT"], current_app.config["AI_DISCLAIMER"], current_app.config["UNCERTAINTY_THRESHOLD"], report_id=report.id, generated_at=datetime.now(timezone.utc))
    session.commit()
    current_app.logger.info("audit report_created user_id=%s scan_id=%s", current_user.id, scan.id)
    record_audit("report_created", current_user.id, f"scan_id={scan.id}")
    return redirect(url_for("reports.download", report_id=report.id))


@reports_bp.get("/reports/<int:report_id>")
@login_required
def download(report_id: int):
    report = get_session().get(Report, report_id)
    if report is None or report.prediction.scan.patient.user_id != current_user.id:
        abort(404)
    path = Path(report.pdf_path)
    if not path.is_file():
        abort(404)
    current_app.logger.info("audit report_download user_id=%s report_id=%s", current_user.id, report.id)
    record_audit("report_download", current_user.id, f"report_id={report.id}")
    return send_file(path, mimetype="application/pdf", as_attachment=True, download_name="medscan-report.pdf")


def _owned_scan(scan_id: int) -> Scan:
    scan = get_session().get(Scan, scan_id)
    if scan is None or scan.patient.user_id != current_user.id:
        abort(404)
    return scan
