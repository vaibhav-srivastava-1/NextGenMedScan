from sqlalchemy import select

from app.models import User

FOOTER = "CAP679 research prototype · Not a medical device"
PASSWORD = "correct1horse"


def _account(client, session, role="user"):
    client.post(
        "/register",
        data={"name": "Ada Lovelace", "email": "ada@example.com", "password": PASSWORD, "confirm_password": PASSWORD},
    )
    if role != "user":
        user = session.scalar(select(User).where(User.email == "ada@example.com"))
        user.role = role
        session.commit()
        client.post("/logout")
        client.post("/login", data={"email": "ada@example.com", "password": PASSWORD})


def test_public_pages_have_footer_and_theme(client):
    for path in ("/", "/register", "/login", "/reset"):
        response = client.get(path)
        assert response.status_code == 200
        page = response.get_data(as_text=True)
        assert FOOTER in page
        assert "medscan-theme" in page
        assert ">Light<" in page
        assert ">Dark<" in page
        assert ">Auto<" in page
        assert "90%" not in page


def test_signed_in_shells_do_not_invent_results(client, session):
    _account(client, session)
    records = client.get("/records")
    analyse = client.get("/analyse")
    result = client.get("/result")
    assert records.status_code == analyse.status_code == result.status_code == 200
    for response in (records, analyse, result):
        page = response.get_data(as_text=True)
        assert FOOTER in page
        assert "Pneumonia check" in page
        assert "confidence" not in page.lower() or "does not invent" in page.lower()
    assert b"No patient records yet" in records.data
    assert b"does not produce a finding" in analyse.data
    assert b"does not invent a finding" in result.data


def test_admin_page_is_limited_to_admins(client, session):
    _account(client, session, role="user")
    denied = client.get("/admin")
    assert denied.status_code == 403
    assert FOOTER.encode() in denied.data
    client.post("/logout")
    user = session.scalar(select(User).where(User.email == "ada@example.com"))
    user.role = "admin"
    session.commit()
    client.post("/login", data={"email": "ada@example.com", "password": PASSWORD})
    allowed = client.get("/admin")
    assert allowed.status_code == 200
    assert b"Deactivate" in allowed.data
    assert FOOTER.encode() in allowed.data


def test_missing_page_keeps_the_footer(client):
    response = client.get("/missing")
    assert response.status_code == 404
    assert FOOTER.encode() in response.data


def test_anonymous_analyse_redirects_to_sign_in(client):
    response = client.get("/analyse")
    assert response.status_code == 302
    assert "/login" in response.headers["Location"]
    page = client.get("/login?next=/analyse")
    assert b"Sign in to continue." in page.data
