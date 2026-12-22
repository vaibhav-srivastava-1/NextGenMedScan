"""Create the optional admin from ADMIN_EMAIL and ADMIN_PASSWORD."""

from __future__ import annotations

import logging

from sqlalchemy import select

from app.auth.passwords import hash_password, password_error
from app.auth.service import normalize_email, registration_error
from app.extensions import get_session
from app.models import User

logger = logging.getLogger("medscan.auth")


def seed_admin(app) -> None:
    email = normalize_email(app.config.get("ADMIN_EMAIL"))
    password = app.config.get("ADMIN_PASSWORD") or ""
    if not email and not password:
        return
    error = registration_error("Administrator", email, password, password)
    if error:
        logger.warning("Admin account was not created: %s", error)
        return
    session = get_session()
    try:
        existing = session.scalar(select(User).where(User.email == email))
        if existing is not None:
            logger.info("Admin seed skipped; %s already exists.", email)
            return
        session.add(
            User(
                name="Administrator",
                email=email,
                password_hash=hash_password(password, int(app.config["BCRYPT_ROUNDS"])),
                role="admin",
                is_active=True,
            )
        )
        session.commit()
        logger.info("Admin account created for %s.", email)
    finally:
        session.remove()
