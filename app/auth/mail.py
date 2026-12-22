"""Send a reset link, or log it when SMTP is not configured."""

from __future__ import annotations

import logging
import smtplib
from email.message import EmailMessage

logger = logging.getLogger("medscan.auth")


def deliver_reset_link(app, recipient: str, link: str) -> str:
    """Return logged, sent, or failed. Never claims an email was sent unless it was."""
    server = (app.config.get("MAIL_SERVER") or "").strip()
    if not server:
        logger.warning("Password reset link for %s (email not sent): %s", recipient, link)
        return "logged"
    message = EmailMessage()
    message["Subject"] = "MedScan AI password reset"
    sender = app.config.get("MAIL_FROM") or app.config.get("MAIL_USERNAME") or "noreply@localhost"
    message["From"] = sender
    message["To"] = recipient
    message.set_content(
        "Use this link to reset your MedScan AI password. "
        "It expires in one hour and works once.\n\n"
        f"{link}\n"
    )
    try:
        with smtplib.SMTP(server, int(app.config.get("MAIL_PORT") or 587), timeout=10) as smtp:
            if app.config.get("MAIL_USE_TLS"):
                smtp.starttls()
            username = app.config.get("MAIL_USERNAME") or ""
            if username:
                smtp.login(username, app.config.get("MAIL_PASSWORD") or "")
            smtp.send_message(message)
    except OSError as exc:
        logger.warning(
            "Password reset email failed for %s (%s). Link written to log: %s",
            recipient,
            exc,
            link,
        )
        return "failed"
    logger.info("Password reset email sent to %s", recipient)
    return "sent"
