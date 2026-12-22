"""Plain A4 screening reports for stored scans."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from sqlalchemy import select

from app.extensions import get_session
from app.models import PneumoniaCheck, Scan
from app.severity import describe_severity


def build_pdf(scan: Scan, destination: Path, footer: str, disclaimer: str, uncertainty_threshold: float = 0.60, *, report_id: int | None = None, generated_at: datetime | None = None) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if scan.modality != "chest_xray":
        _build_legacy_pdf(scan, destination, footer, disclaimer, uncertainty_threshold)
        return
    experimental = get_session().scalar(select(PneumoniaCheck).where(PneumoniaCheck.scan_id == scan.id))
    pdf = canvas.Canvas(str(destination), pagesize=A4)
    width, height = A4
    pdf.setTitle("MedScan AI screening report")
    pdf.setFillColor(colors.black)
    pdf.setStrokeColor(colors.black)
    y = height - 17 * mm
    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(18 * mm, y, "MedScan AI")
    y -= 7 * mm
    pdf.setFont("Helvetica", 12)
    pdf.drawString(18 * mm, y, "Radiology screening report")
    y -= 6 * mm
    pdf.setFont("Helvetica", 9)
    timestamp = (generated_at or datetime.now(timezone.utc)).astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    pdf.drawString(18 * mm, y, f"Report ID: {report_id if report_id is not None else 'unavailable'}")
    pdf.drawRightString(width - 18 * mm, y, f"Date/time: {timestamp}")
    y -= 8 * mm

    y = _section_heading(pdf, "Patient", y)
    y = _two_column_table(pdf, _patient_rows(scan), y, width) - 4 * mm
    check_name = "Experimental pneumonia check" if experimental is not None else "Seven-class chest X-ray check"
    y = _section_heading(pdf, "Examination", y)
    y = _two_column_table(pdf, [("Scan type", "Chest X-ray"), ("Check", check_name), ("File", scan.original_filename)], y, width) - 4 * mm

    y = _section_heading(pdf, "Findings", y)
    if experimental is not None:
        label = "Signs of pneumonia" if experimental.score >= experimental.threshold else "No pneumonia signs detected"
        finding_lines = ["Pneumonia check (experimental).", f"Result: {label}.", f"Model score: {experimental.score * 100:.1f}%."]
    elif scan.prediction is not None and scan.prediction.model_status == "ok" and scan.prediction.primary_finding:
        finding_lines = [f"Result: {scan.prediction.primary_finding}.", f"Model score: {scan.prediction.confidence * 100:.1f}%."]
        if scan.prediction.ranked_findings:
            finding_lines.append(_finding_lines(scan, uncertainty_threshold)[-1])
    else:
        finding_lines = ["Result: Model not loaded.", "Model score: unavailable."]
    for line in finding_lines:
        y = _wrapped(pdf, line, 18 * mm, y, width - 36 * mm) - 1 * mm

    y = _section_heading(pdf, "Impression", y)
    y = _wrapped(pdf, _impression(scan, experimental), 18 * mm, y, width - 36 * mm) - 3 * mm
    y = _section_heading(pdf, "Images", y)
    image_y = y - 64 * mm
    _draw_labeled_image(pdf, Path(scan.storage_path), "X-ray", 18 * mm, image_y, 58 * mm)
    heatmap = _heatmap_path(scan, experimental)
    _draw_labeled_image(pdf, heatmap, "Pneumonia heatmap" if experimental is not None else "Grad-CAM heatmap", 112 * mm, image_y, 58 * mm)
    y = image_y - 8 * mm

    y = _section_heading(pdf, "Limitations", y)
    limitations = ["False alarms and missed cases are possible.", "The heatmap does not locate disease."]
    if experimental is None:
        limitations.append("Experimental seven-class check. Unreliable, especially on children's X-rays. A doctor must confirm every result.")
    for line in limitations:
        y = _wrapped(pdf, line, 18 * mm, y, width - 36 * mm)
    y = _wrapped(pdf, disclaimer, 18 * mm, y, width - 36 * mm)
    y -= 3 * mm
    y = _section_heading(pdf, "Doctor review", y)
    pdf.setFont("Helvetica", 10)
    for label in ("Reviewed by:", "Signature:", "Date:"):
        pdf.drawString(18 * mm, y, label)
        pdf.line(48 * mm, y - 1, width - 18 * mm, y - 1)
        y -= 8 * mm
    _footer(pdf, width, footer, 1)
    pdf.showPage()
    pdf.save()


def _patient_rows(scan: Scan) -> list[tuple[str, str]]:
    patient = scan.patient
    rows = [("Name", patient.name)]
    if patient.external_id:
        rows.append(("Patient ID", patient.external_id))
    if patient.sex:
        rows.append(("Sex", patient.sex))
    if patient.date_of_birth:
        rows.append(("Date of birth", patient.date_of_birth.isoformat()))
    return rows


def _two_column_table(pdf, rows: list[tuple[str, str]], y: float, width: float) -> float:
    for index in range(0, len(rows), 2):
        left = rows[index]
        right = rows[index + 1] if index + 1 < len(rows) else ("", "")
        pdf.setFont("Helvetica-Bold", 9)
        pdf.drawString(18 * mm, y, f"{left[0]}:")
        pdf.setFont("Helvetica", 9)
        pdf.drawString(43 * mm, y, left[1])
        if right[0]:
            pdf.setFont("Helvetica-Bold", 9)
            pdf.drawString(108 * mm, y, f"{right[0]}:")
            pdf.setFont("Helvetica", 9)
            pdf.drawString(138 * mm, y, right[1])
        pdf.line(18 * mm, y - 2 * mm, width - 18 * mm, y - 2 * mm)
        y -= 6 * mm
    return y


def _section_heading(pdf, title: str, y: float) -> float:
    pdf.setFont("Helvetica-Bold", 11)
    pdf.drawString(18 * mm, y, title)
    pdf.line(18 * mm, y - 1.5 * mm, 192 * mm, y - 1.5 * mm)
    return y - 6 * mm


def _draw_labeled_image(pdf, path: Path | None, label: str, x: float, y: float, box: float) -> None:
    pdf.setFont("Helvetica-Bold", 9)
    pdf.drawCentredString(x + box / 2, y + box + 4 * mm, label)
    if path is not None and path.is_file():
        pdf.drawImage(str(path), x, y, width=box, height=box, preserveAspectRatio=True, anchor="sw", mask="auto")
    else:
        pdf.setFont("Helvetica", 9)
        pdf.drawCentredString(x + box / 2, y + box / 2, "Image unavailable")


def _heatmap_path(scan: Scan, experimental: PneumoniaCheck | None) -> Path | None:
    value = experimental.gradcam_path if experimental is not None else (scan.prediction.gradcam_path if scan.prediction else None)
    return Path(value) if value else None


def _impression(scan: Scan, experimental: PneumoniaCheck | None) -> str:
    if experimental is not None:
        label = "Signs of pneumonia" if experimental.score >= experimental.threshold else "No pneumonia signs detected"
        return f"Screening result: {label}. Not a diagnosis; doctor confirmation required."
    prediction = scan.prediction
    if prediction is not None and prediction.model_status == "ok" and prediction.primary_finding:
        return f"Screening result recorded as {prediction.primary_finding}. Not a diagnosis; doctor confirmation required."
    return "Screening result unavailable. Doctor review required; this is not a diagnosis."


def _footer(pdf, width: float, configured_footer: str, page_number: int) -> None:
    pdf.setFont("Helvetica", 8)
    pdf.drawString(18 * mm, 10 * mm, f"Research prototype, not a medical device | {configured_footer}")
    pdf.drawRightString(width - 18 * mm, 10 * mm, f"Page {page_number}")


def _build_legacy_pdf(scan: Scan, destination: Path, footer: str, disclaimer: str, uncertainty_threshold: float) -> None:
    pdf = canvas.Canvas(str(destination), pagesize=A4)
    width, height = A4
    y = height - 18 * mm
    pdf.setTitle("MedScan AI report")
    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(18 * mm, y, "MedScan AI")
    y -= 8 * mm
    y = _line(pdf, "Research report", 18 * mm, y)
    y -= 4 * mm
    patient = scan.patient
    y = _line(pdf, f"Patient: {patient.name}", 18 * mm, y, "Helvetica-Bold", 12)
    if patient.external_id:
        y = _line(pdf, f"Patient id: {patient.external_id}", 18 * mm, y)
    if patient.sex:
        y = _line(pdf, f"Sex: {patient.sex}", 18 * mm, y)
    if patient.date_of_birth:
        y = _line(pdf, f"Date of birth: {patient.date_of_birth.isoformat()}", 18 * mm, y)
    y = _line(pdf, "Scan type: Brain MRI", 18 * mm, y)
    y = _line(pdf, f"File: {scan.original_filename}", 18 * mm, y)
    for paragraph in _finding_lines(scan, uncertainty_threshold):
        y = _wrapped(pdf, paragraph, 18 * mm, y, width - 36 * mm)
    _wrapped(pdf, disclaimer, 18 * mm, y - 4 * mm, width - 36 * mm)
    pdf.setFont("Helvetica", 8)
    pdf.drawString(18 * mm, 12 * mm, footer)
    pdf.drawRightString(width - 18 * mm, 12 * mm, "Page 1")
    pdf.showPage()
    pdf.save()


def _finding_lines(scan: Scan, uncertainty_threshold: float = 0.60) -> list[str]:
    experimental = get_session().scalar(select(PneumoniaCheck).where(PneumoniaCheck.scan_id == scan.id))
    prediction = scan.prediction
    if experimental is not None and (prediction is None or prediction.model_status == "not_loaded"):
        lines = []
    elif prediction is None or prediction.model_status == "not_loaded":
        lines = ["Model not loaded. No finding and no confidence are available.", "not calibrated"]
    else:
        lines = _status_lines(prediction)
        if scan.modality == "chest_xray" and prediction.model_status == "ok" and prediction.confidence is not None and prediction.confidence < uncertainty_threshold:
            lines.insert(0, "Uncertain - specialist review needed (threshold not clinically validated).")
            lines = ["Specialist review needed" if line.startswith(("low.", "moderate.", "high.", "none.")) else line for line in lines]
        if not prediction.calibrated:
            lines.append("not calibrated")
    if experimental is not None:
        label = "Signs of pneumonia" if experimental.score >= experimental.threshold else "No pneumonia signs detected"
        lines.extend(["Pneumonia check (experimental).", f"{label}.", f"Score: {experimental.score * 100:.1f}%.", "Decision support only. False alarms and missed cases are possible. Not a diagnosis."])
    return lines


def _status_lines(prediction) -> list[str]:
    if prediction is None or prediction.model_status == "not_loaded":
        return ["Model not loaded. No finding and no confidence are available."]
    if prediction.model_status == "heuristic":
        score_text = f"{prediction.heuristic_score:.2f}" if prediction.heuristic_score is not None else "unavailable"
        return ["Heuristic result — not validated.", f"Label: {prediction.primary_finding}.", f"Heuristic score (not a probability): {score_text}."]
    if prediction.model_status == "ok" and prediction.confidence is not None and prediction.primary_finding:
        lines = [f"Finding: {prediction.primary_finding}.", f"Confidence: {prediction.confidence * 100:.1f}%."]
        if prediction.severity:
            lines.append(describe_severity(prediction.severity))
        if prediction.ranked_findings:
            import json
            ranked = json.loads(prediction.ranked_findings)
            lines.append("Ranked findings: " + ", ".join(f"{item['finding']} {item['confidence'] * 100:.1f}%" for item in ranked) + ".")
        return lines
    return ["Model not loaded. No finding and no confidence are available."]


def _line(pdf, text, x, y, font="Helvetica", size=10):
    pdf.setFont(font, size)
    pdf.drawString(x, y, text)
    return y - (size + 3)


def _wrapped(pdf, text, x, y, max_width, font="Helvetica", size=10, leading=13):
    pdf.setFont(font, size)
    line = ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if pdf.stringWidth(trial, font, size) > max_width and line:
            pdf.drawString(x, y, line)
            y -= leading
            line = word
        else:
            line = trial
    if line:
        pdf.drawString(x, y, line)
        y -= leading
    return y
