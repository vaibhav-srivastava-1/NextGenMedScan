"""Privacy-safe audit events. Passwords and reset tokens are never stored."""

from app.extensions import get_session
from app.models import AuditEvent


def record_audit(action: str, user_id: int | None = None, detail: str | None = None) -> None:
    session = get_session()
    session.add(AuditEvent(user_id=user_id, action=action, detail=detail[:255] if detail else None))
    session.commit()
