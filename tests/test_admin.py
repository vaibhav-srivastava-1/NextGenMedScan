from sqlalchemy import select

from app.models import User

PASSWORD = "correct1horse"


def _register(client, email, name="Ada"):
    client.post(
        "/register",
        data={"name": name, "email": email, "password": PASSWORD, "confirm_password": PASSWORD},
    )


def _promote(session, email):
    user = session.scalar(select(User).where(User.email == email))
    user.role = "admin"
    session.commit()
    return user


def test_admin_can_deactivate_activate_and_delete_a_user(client, session):
    _register(client, "admin@example.com", "Admin")
    _promote(session, "admin@example.com")
    client.post("/logout")
    _register(client, "member@example.com", "Member")
    client.post("/logout")
    client.post("/login", data={"email": "admin@example.com", "password": PASSWORD})
    member = session.scalar(select(User).where(User.email == "member@example.com"))
    turned_off = client.post(f"/admin/users/{member.id}/deactivate", follow_redirects=True)
    assert b"User deactivated." in turned_off.data
    session.refresh(member)
    assert member.is_active is False
    client.post("/logout")
    blocked = client.post("/login", data={"email": "member@example.com", "password": PASSWORD})
    assert blocked.status_code == 403
    client.post("/login", data={"email": "admin@example.com", "password": PASSWORD})
    client.post(f"/admin/users/{member.id}/activate", follow_redirects=True)
    session.refresh(member)
    assert member.is_active is True
    client.post(f"/admin/users/{member.id}/delete", follow_redirects=True)
    assert session.scalar(select(User).where(User.email == "member@example.com")) is None


def test_last_active_admin_cannot_be_deactivated_or_deleted(client, session):
    _register(client, "admin@example.com", "Admin")
    admin = _promote(session, "admin@example.com")
    client.post("/logout")
    client.post("/login", data={"email": "admin@example.com", "password": PASSWORD})
    kept = client.post(f"/admin/users/{admin.id}/deactivate", follow_redirects=True)
    assert b"last active admin" in kept.data
    session.refresh(admin)
    assert admin.is_active is True
    still = client.post(f"/admin/users/{admin.id}/delete", follow_redirects=True)
    assert b"last active admin" in still.data
    assert session.get(User, admin.id) is not None


def test_member_cannot_open_admin_actions(client, session):
    _register(client, "member@example.com", "Member")
    user = session.scalar(select(User).where(User.email == "member@example.com"))
    assert client.post(f"/admin/users/{user.id}/delete").status_code == 403
