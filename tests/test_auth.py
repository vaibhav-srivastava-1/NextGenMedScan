import logging
import re
from datetime import datetime, timedelta, timezone

from sqlalchemy import select

from app import create_app
from app.auth.passwords import password_error
from app.auth.seed import seed_admin
from app.config import TestConfig
from app.models import User

FOOTER = "CAP679 research prototype · Not a medical device"
PASSWORD = "correct1horse"


def test_csrf_blocks_missing_token_and_accepts_form_token(app):
    app.config["WTF_CSRF_ENABLED"] = True
    client = app.test_client()
    assert client.post("/register", data={}).status_code == 400
    page = client.get("/register").get_data(as_text=True)
    token = re.search(r'name="csrf_token" value="([^"]+)"', page).group(1)
    response = client.post("/register", data={"csrf_token": token, "name": "Ada", "email": "csrf@example.com", "password": PASSWORD, "confirm_password": PASSWORD})
    assert response.status_code == 302


def test_failed_login_is_limited_after_five_attempts(app):
    client = app.test_client()
    for _ in range(5):
        response = client.post(
            "/login",
            data={"email": "nobody@example.com", "password": "wrong"},
            environ_base={"REMOTE_ADDR": "192.0.2.77"},
        )
        assert response.status_code == 401
    blocked = client.post(
        "/login",
        data={"email": "nobody@example.com", "password": "wrong"},
        environ_base={"REMOTE_ADDR": "192.0.2.77"},
    )
    assert blocked.status_code == 429


def test_password_rules():
    assert password_error("short1", "short1")
    assert password_error("longpassword", "longpassword")
    assert password_error("12345678", "12345678")
    assert password_error("correct1horse", "other1horse")
    assert password_error("a" * 80 + "1", "a" * 80 + "1")
    assert password_error("пароль12", "пароль12") is None
    assert password_error(PASSWORD, PASSWORD) is None


def test_register_login_logout_and_bcrypt_cost(client, session):
    created = client.post(
        "/register",
        data={"name": "Ada Lovelace", "email": "Ada@Example.com", "password": PASSWORD, "confirm_password": PASSWORD},
        follow_redirects=True,
    )
    assert created.status_code == 200
    assert b"Account created." in created.data
    assert b"Ada Lovelace" in created.data
    assert FOOTER.encode() in created.data
    user = session.scalar(select(User).where(User.email == "ada@example.com"))
    assert user.password_hash.startswith("$2b$12$")
    assert user.role == "user"

    client.post("/logout")
    signed_in = client.post(
        "/login",
        data={"email": "ada@example.com", "password": PASSWORD},
        follow_redirects=True,
    )
    assert b"Log out" in signed_in.data
    client.post("/logout")
    records = client.get("/records")
    assert records.status_code == 302
    assert "/login" in records.headers["Location"]


def test_duplicate_email_is_rejected_case_insensitively(client, session):
    first = {
        "name": "Ada",
        "email": "ada@example.com",
        "password": PASSWORD,
        "confirm_password": PASSWORD,
    }
    assert client.post("/register", data=first).status_code == 302
    client.post("/logout")
    second = dict(first, email="ADA@example.com", name="Other")
    rejected = client.post("/register", data=second)
    assert rejected.status_code == 400
    assert b"already exists" in rejected.data
    emails = session.scalars(select(User.email)).all()
    assert emails == ["ada@example.com"]


def test_register_rejects_weak_and_mismatched_passwords(client):
    base = {"name": "Ada", "email": "ada@example.com", "password": "password", "confirm_password": "password"}
    weak = client.post("/register", data=base)
    assert weak.status_code == 400
    assert b"letter and a number" in weak.data
    mismatch = client.post(
        "/register",
        data=dict(base, password=PASSWORD, confirm_password="correct2horse"),
    )
    assert mismatch.status_code == 400
    assert b"do not match" in mismatch.data


def test_inactive_user_cannot_sign_in(client, session):
    client.post(
        "/register",
        data={"name": "Ada", "email": "ada@example.com", "password": PASSWORD, "confirm_password": PASSWORD},
    )
    client.post("/logout")
    user = session.scalar(select(User).where(User.email == "ada@example.com"))
    user.is_active = False
    session.commit()
    wrong = client.post("/login", data={"email": "ada@example.com", "password": "wrong1234"})
    assert wrong.status_code == 401
    assert b"Invalid email or password." in wrong.data
    blocked = client.post("/login", data={"email": "ada@example.com", "password": PASSWORD})
    assert blocked.status_code == 403
    assert b"This account is deactivated." in blocked.data
    assert b"Log out" not in blocked.data


def test_reset_logs_link_when_smtp_is_unset_and_token_works_once(client, session, caplog):
    client.post(
        "/register",
        data={"name": "Ada", "email": "ada@example.com", "password": PASSWORD, "confirm_password": PASSWORD},
    )
    client.post("/logout")
    caplog.set_level(logging.WARNING, logger="medscan.auth")
    response = client.post("/reset", data={"email": "ada@example.com"}, follow_redirects=True)
    body = response.get_data(as_text=True)
    assert "written to the server log" in body
    assert "Email was not sent because MAIL_SERVER is not set." in body
    match = re.search(r"/reset/([^/\s]+)", caplog.text)
    assert match
    token = match.group(1)
    assert token not in body
    user = session.scalar(select(User).where(User.email == "ada@example.com"))
    assert user.reset_token_hash != token
    assert len(user.reset_token_hash) == 64

    page = client.get(f"/reset/{token}")
    assert page.status_code == 200
    assert b"Choose a new password" in page.data
    updated = client.post(
        f"/reset/{token}",
        data={"password": "newpassword2", "confirm_password": "newpassword2"},
        follow_redirects=True,
    )
    assert b"Password updated." in updated.data
    reused = client.get(f"/reset/{token}")
    assert reused.status_code == 400
    assert b"invalid or has expired" in reused.data

    old = client.post("/login", data={"email": "ada@example.com", "password": PASSWORD})
    assert old.status_code == 401
    new = client.post("/login", data={"email": "ada@example.com", "password": "newpassword2"}, follow_redirects=True)
    assert b"Log out" in new.data


def test_expired_reset_token_is_rejected(client, session):
    client.post(
        "/register",
        data={"name": "Ada", "email": "ada@example.com", "password": PASSWORD, "confirm_password": PASSWORD},
    )
    client.post("/logout")
    with client.application.app_context():
        prepare_and_expire(session)
    expired = client.post(
        "/reset/not-the-real-token",
        data={"password": "newpassword2", "confirm_password": "newpassword2"},
    )
    assert expired.status_code == 400
    user = session.scalar(select(User).where(User.email == "ada@example.com"))
    user.reset_expires = datetime.now(timezone.utc) - timedelta(minutes=5)
    session.commit()
    raw = "expired-token-value"
    from app.auth.service import hash_token

    user.reset_token_hash = hash_token(raw)
    session.commit()
    rejected = client.post(
        f"/reset/{raw}",
        data={"password": "newpassword2", "confirm_password": "newpassword2"},
    )
    assert rejected.status_code == 400
    assert b"invalid or has expired" in rejected.data


def prepare_and_expire(session):
    return None


def test_unknown_email_is_not_told_a_link_was_sent(client):
    response = client.post("/reset", data={"email": "missing@example.com"})
    assert response.status_code == 404
    assert b"No account is registered" in response.data
    assert b"written to the server log" not in response.data


def test_failed_smtp_is_not_reported_as_sent(client, app, caplog, monkeypatch):
    client.post(
        "/register",
        data={"name": "Ada", "email": "ada@example.com", "password": PASSWORD, "confirm_password": PASSWORD},
    )
    client.post("/logout")
    app.config["MAIL_SERVER"] = "smtp.example.com"

    class BrokenSmtp:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            raise OSError("connection refused")

        def __exit__(self, *args):
            return False

    monkeypatch.setattr("app.auth.mail.smtplib.SMTP", BrokenSmtp)
    caplog.set_level(logging.WARNING, logger="medscan.auth")
    response = client.post("/reset", data={"email": "ada@example.com"}, follow_redirects=True)
    text = response.get_data(as_text=True)
    assert "Email could not be sent." in text
    assert "Password reset email sent." not in text
    assert "/reset/" in caplog.text


def test_login_ignores_offsite_next(client):
    client.post(
        "/register",
        data={"name": "Ada", "email": "ada@example.com", "password": PASSWORD, "confirm_password": PASSWORD},
    )
    client.post("/logout")
    response = client.post(
        "/login",
        data={"email": "ada@example.com", "password": PASSWORD, "next": "https://evil.example/phish"},
    )
    assert response.status_code == 302
    assert "evil.example" not in response.headers["Location"]
    client.post("/logout")
    allowed = client.post(
        "/login",
        data={"email": "ada@example.com", "password": PASSWORD, "next": "/records"},
    )
    assert allowed.headers["Location"].endswith("/records")


def test_seed_admin_creates_one_active_admin():
    class Cfg(TestConfig):
        TESTING = False
        ADMIN_EMAIL = "Admin@Example.com"
        ADMIN_PASSWORD = "adminpass1"

    application = create_app(Cfg)
    with application.app_context():
        session = application.extensions["db_session"]
        user = session.scalar(select(User))
        assert user.email == "admin@example.com"
        assert user.role == "admin"
        assert user.is_active is True
        assert user.password_hash.startswith("$2b$12$")
        seed_admin(application)
        assert len(session.scalars(select(User)).all()) == 1
        session.remove()
        application.extensions["engine"].dispose()


def test_seed_skips_a_weak_admin_password(caplog):
    class Cfg(TestConfig):
        TESTING = False
        ADMIN_EMAIL = "admin@example.com"
        ADMIN_PASSWORD = "short"

    caplog.set_level(logging.WARNING, logger="medscan.auth")
    application = create_app(Cfg)
    with application.app_context():
        session = application.extensions["db_session"]
        assert session.scalar(select(User.id)) is None
        assert "was not created" in caplog.text
        session.remove()
        application.extensions["engine"].dispose()
