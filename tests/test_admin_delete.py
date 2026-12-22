import io
from pathlib import Path

from PIL import Image
from sqlalchemy import select

from app.models import AuditEvent, Feedback, PneumoniaCheck, Scan, User

PASSWORD = "correct1horse"


def _register(client, email, name):
    client.post("/register", data={"name": name, "email": email, "password": PASSWORD, "confirm_password": PASSWORD})


def test_delete_user_with_pneumonia_check_feedback_and_audit(client, session):
    _register(client, "member@example.com", "Member")
    image = io.BytesIO()
    Image.linear_gradient("L").save(image, format="PNG")
    image.seek(0)
    client.post("/analyse", data={"name": "P", "modality": "chest_xray", "confirm_scan_type": "yes",
                                  "image": (image, "cxr.png")})
    member = session.scalar(select(User).where(User.email == "member@example.com"))
    scan = session.scalar(select(Scan))
    heatmap = Path(scan.storage_path).with_name("check.pneumonia.gradcam.png")
    heatmap.write_bytes(b"x")
    session.add(PneumoniaCheck(scan_id=scan.id, score=0.9, threshold=0.3, patient_group="child",
                               gradcam_path=str(heatmap)))
    session.add(Feedback(user_id=member.id, scan_id=scan.id, choice="agree"))
    session.commit()
    assert session.scalar(select(AuditEvent).where(AuditEvent.user_id == member.id)) is not None
    stored, member_id = Path(scan.storage_path), member.id
    client.post("/logout")

    _register(client, "boss@example.com", "Boss")
    boss = session.scalar(select(User).where(User.email == "boss@example.com"))
    boss.role = "admin"
    session.commit()
    client.post("/logout")
    client.post("/login", data={"email": "boss@example.com", "password": PASSWORD})

    response = client.post(f"/admin/users/{member_id}/delete", follow_redirects=True)

    assert response.status_code == 200
    session.expire_all()
    assert session.scalar(select(User).where(User.id == member_id)) is None
    assert session.scalar(select(PneumoniaCheck)) is None
    assert session.scalar(select(Feedback)) is None
    assert not stored.exists() and not heatmap.exists()
