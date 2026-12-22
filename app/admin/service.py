"""Activate, deactivate, and delete users. The last active admin stays in place."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import delete, or_, select, update

from app.extensions import get_session
from app.models import AuditEvent, Feedback, PneumoniaCheck, User
from app.scans.uploads import source_path_for


class AdminActionError(Exception):
    pass


def list_users() -> list[User]:
    return list(get_session().scalars(select(User).order_by(User.created_at.asc())))


def set_active(user_id: int, active: bool) -> None:
    session = get_session()
    user = session.get(User, user_id)
    if user is None:
        raise AdminActionError("That user does not exist.")
    if user.is_active and not active:
        _keep_an_active_admin(user, "deactivated")
    user.is_active = active
    session.commit()


def delete_user(user_id: int) -> None:
    session = get_session()
    user = session.get(User, user_id)
    if user is None:
        raise AdminActionError("That user does not exist.")
    if user.role == "admin" and user.is_active:
        _keep_an_active_admin(user, "deleted")
    paths = _user_files(user)
    scan_ids = [scan.id for patient in user.patients for scan in patient.scans]
    try:
        # These tables are not covered by the ORM cascades, so clear them first.
        session.execute(delete(PneumoniaCheck).where(PneumoniaCheck.scan_id.in_(scan_ids)))
        session.execute(delete(Feedback).where(or_(Feedback.user_id == user.id, Feedback.scan_id.in_(scan_ids))))
        # Keep the audit history, without the link to the removed account.
        session.execute(update(AuditEvent).where(AuditEvent.user_id == user.id).values(user_id=None))
        session.delete(user)
        session.commit()
    except Exception:
        session.rollback()
        raise
    # Files go only after the database delete has succeeded.
    for path in paths:
        path.unlink(missing_ok=True)


def _keep_an_active_admin(user: User, action: str) -> None:
    if user.role != "admin" or not user.is_active:
        return
    session = get_session()
    others = session.scalars(
        select(User.id).where(User.role == "admin", User.is_active.is_(True), User.id != user.id)
    ).first()
    if others is None:
        raise AdminActionError(f"The last active admin cannot be {action}.")


def _user_files(user: User) -> list[Path]:
    paths: list[Path] = []
    for patient in user.patients:
        for scan in patient.scans:
            paths += [Path(scan.storage_path), source_path_for(scan)]
            check = get_session().scalar(select(PneumoniaCheck).where(PneumoniaCheck.scan_id == scan.id))
            if check is not None and check.gradcam_path:
                paths.append(Path(check.gradcam_path))
            prediction = scan.prediction
            if prediction is not None:
                if prediction.gradcam_path:
                    paths.append(Path(prediction.gradcam_path))
                paths += [Path(report.pdf_path) for report in prediction.reports]
    return paths
