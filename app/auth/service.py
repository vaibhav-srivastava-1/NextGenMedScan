"""Register, authenticate, and issue single-use password-reset tokens."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from datetime import datetime, timedelta, timezone

from flask import current_app
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.auth.passwords import hash_password, verify_password
from app.extensions import get_session
from app.models import User

_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def normalize_email(value: str | None) -> str:
    return (value or "").strip().lower()


def registration_error(name: str | None, email: str | None, password: str, confirm: str) -> str | None:
    from app.auth.passwords import password_error

    cleaned_name = (name or "").strip()
    if not cleaned_name:
        return "Name is required."
    if len(cleaned_name) > 120:
        return "Name must be 120 characters or fewer."
    if not _EMAIL.match(normalize_email(email)):
        return "Enter a valid email address."
    return password_error(password, confirm)


def register_user(name: str, email: str, password: str) -> tuple[User | None, str | None]:
    session = get_session()
    normalized = normalize_email(email)
    existing = session.scalar(select(User.id).where(User.email == normalized))
    if existing is not None:
        return None, "An account with that email already exists."
    user = User(
        name=name.strip(),
        email=normalized,
        password_hash=hash_password(password, int(current_app.config["BCRYPT_ROUNDS"])),
        role="user",
        is_active=True,
    )
    session.add(user)
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        return None, "An account with that email already exists."
    return user, None


def authenticate(email: str | None, password: str) -> tuple[str, User | None]:
    session = get_session()
    user = session.scalar(select(User).where(User.email == normalize_email(email)))
    if user is None or not verify_password(password or "", user.password_hash):
        return "invalid", None
    if not user.is_active:
        return "inactive", None
    return "ok", user


def prepare_password_reset(email: str | None) -> tuple[str, str | None]:
    session = get_session()
    user = session.scalar(select(User).where(User.email == normalize_email(email)))
    if user is None:
        return "no_account", None
    if not user.is_active:
        return "inactive", None
    raw = secrets.token_urlsafe(32)
    user.reset_token_hash = hash_token(raw)
    hours = int(current_app.config["RESET_TOKEN_HOURS"])
    user.reset_expires = datetime.now(timezone.utc) + timedelta(hours=hours)
    session.commit()
    return "issued", raw


def reset_token_status(raw_token: str) -> str:
    """Return ok, invalid, or inactive. Does not change the account."""
    digest = hash_token(raw_token or "")
    session = get_session()
    user = session.scalar(select(User).where(User.reset_token_hash == digest))
    if user is None or not _token_current(user, digest):
        return "invalid"
    if not user.is_active:
        return "inactive"
    return "ok"


def complete_password_reset(raw_token: str, password: str, confirm: str) -> str | None:
    from app.auth.passwords import password_error

    status = reset_token_status(raw_token)
    if status == "invalid":
        return "This reset link is invalid or has expired."
    if status == "inactive":
        return "This account is deactivated."
    rule_error = password_error(password, confirm)
    if rule_error:
        return rule_error
    digest = hash_token(raw_token or "")
    session = get_session()
    user = session.scalar(select(User).where(User.reset_token_hash == digest))
    if user is None or not _token_current(user, digest):
        return "This reset link is invalid or has expired."
    user.password_hash = hash_password(password, int(current_app.config["BCRYPT_ROUNDS"]))
    user.reset_token_hash = None
    user.reset_expires = None
    session.commit()
    return None


def hash_token(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _token_current(user: User, digest: str) -> bool:
    if not user.reset_token_hash or not hmac.compare_digest(user.reset_token_hash, digest):
        return False
    expires = user.reset_expires
    if expires is None:
        return False
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=timezone.utc)
    return expires > datetime.now(timezone.utc)
