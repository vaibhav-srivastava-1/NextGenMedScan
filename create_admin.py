"""Create an admin account on this computer. Run after the first start."""
from getpass import getpass

from sqlalchemy import select

from app import create_app
from app.auth.seed import seed_admin
from app.auth.service import normalize_email, registration_error
from app.extensions import get_session
from app.models import User

app = create_app()
email = normalize_email(input("Admin email (not one already registered): "))
print("The password stays hidden while you type.")
password = getpass("Password (8+ characters, a letter and a number): ")
confirm = getpass("Type it again: ")

with app.app_context():
    error = registration_error("Administrator", email, password, confirm)
    if not error and get_session().scalar(select(User.id).where(User.email == email)):
        error = "That email already has an account. Use a different one."
    if error:
        raise SystemExit(f"Not created: {error}")
    app.config.update(ADMIN_EMAIL=email, ADMIN_PASSWORD=password)
    seed_admin(app)
    created = get_session().scalar(select(User.id).where(User.email == email, User.role == "admin"))
    print("Admin created. Sign in on the website with it." if created else "Not created.")
