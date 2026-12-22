"""Password rules and bcrypt hashes. Cost comes from BCRYPT_ROUNDS (12)."""

from __future__ import annotations

import bcrypt

def password_error(password: str, confirm: str) -> str | None:
    password = password or ""
    confirm = confirm or ""
    if password != confirm:
        return "Password and confirmation do not match."
    long_enough = len(password) >= 8
    has_letter = any(character.isalpha() for character in password)
    has_number = any(character.isdigit() for character in password)
    if not long_enough or not has_letter or not has_number:
        return "Password must be at least 8 characters and include a letter and a number."
    if len(password.encode("utf-8")) > 72:
        return "Password must be at most 72 bytes."
    return None


def hash_password(password: str, rounds: int) -> str:
    hashed = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt(rounds=rounds))
    return hashed.decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        return False
