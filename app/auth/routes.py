"""Sign-in, registration, and password reset pages."""

from __future__ import annotations

from urllib.parse import urlparse
from collections import defaultdict, deque
import time

from flask import (
    Blueprint,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    url_for,
)
from flask_login import current_user, login_required, login_user, logout_user

from app.auth.mail import deliver_reset_link
from app.auth.service import (
    authenticate,
    complete_password_reset,
    normalize_email,
    prepare_password_reset,
    register_user,
    registration_error,
    reset_token_status,
)
from app.audit import record_audit

auth_bp = Blueprint("auth", __name__)
_failed_logins = defaultdict(deque)

_RESET_MESSAGES = {
    "logged": (
        "Password reset link was written to the server log. "
        "Email was not sent because MAIL_SERVER is not set."
    ),
    "sent": "Password reset email sent.",
    "failed": "Email could not be sent. The reset link was written to the server log.",
}


@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("main.home"))
    name = ""
    email = ""
    if request.method == "POST":
        name = request.form.get("name", "")
        email = request.form.get("email", "")
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")
        error = registration_error(name, email, password, confirm)
        if error:
            return render_template("auth/register.html", error=error, name=name, email=email), 400
        user, error = register_user(name, email, password)
        if error:
            return render_template("auth/register.html", error=error, name=name, email=email), 400
        login_user(user)
        flash("Account created.", "success")
        return redirect(url_for("main.home"))
    return render_template("auth/register.html", error=None, name=name, email=email)


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("main.home"))
    email = ""
    next_url = request.args.get("next", "")
    if request.method == "POST":
        email = request.form.get("email", "")
        password = request.form.get("password", "")
        next_url = request.form.get("next", next_url)
        key = request.remote_addr or "unknown"
        attempts = _failed_logins[key]
        now = time.time()
        while attempts and now - attempts[0] >= current_app.config["FAILED_LOGIN_WINDOW_SECONDS"]:
            attempts.popleft()
        if len(attempts) >= current_app.config["FAILED_LOGIN_LIMIT"]:
            return render_template("auth/login.html", error="Too many failed attempts. Try again later.", email=email, next_url=next_url), 429
        status, user = authenticate(email, password)
        if status == "ok" and user is not None:
            attempts.clear()
            current_app.logger.info("audit login_success user_id=%s", user.id)
            record_audit("login_success", user.id)
            login_user(user)
            flash("Signed in.", "success")
            return redirect(safe_next(next_url))
        if status == "inactive":
            error = "This account is deactivated."
            code = 403
        else:
            attempts.append(now)
            current_app.logger.info("audit login_failure remote=%s", request.remote_addr or "unknown")
            record_audit("login_failure")
            error = "Invalid email or password."
            code = 401
        return render_template("auth/login.html", error=error, email=email, next_url=next_url), code
    return render_template("auth/login.html", error=None, email=email, next_url=next_url)


@auth_bp.post("/logout")
@login_required
def logout():
    logout_user()
    flash("Signed out.", "success")
    return redirect(url_for("main.home"))


@auth_bp.route("/reset", methods=["GET", "POST"])
def reset_request():
    if current_user.is_authenticated:
        return redirect(url_for("main.home"))
    email = ""
    if request.method == "POST":
        email = request.form.get("email", "")
        status, raw = prepare_password_reset(email)
        if status == "no_account":
            error = "No account is registered with that email."
            return render_template("auth/reset_request.html", error=error, email=email), 404
        if status == "inactive":
            error = "This account is deactivated."
            return render_template("auth/reset_request.html", error=error, email=email), 403
        link = url_for("auth.reset_confirm", token=raw, _external=True)
        outcome = deliver_reset_link(current_app, normalize_email(email), link)
        flash(_RESET_MESSAGES[outcome], "warning" if outcome != "sent" else "success")
        return redirect(url_for("auth.login"))
    return render_template("auth/reset_request.html", error=None, email=email)


@auth_bp.route("/reset/<token>", methods=["GET", "POST"])
def reset_confirm(token: str):
    if current_user.is_authenticated:
        return redirect(url_for("main.home"))
    if request.method == "POST":
        error = complete_password_reset(
            token,
            request.form.get("password", ""),
            request.form.get("confirm_password", ""),
        )
        if error:
            code = 400
            return render_template("auth/reset_password.html", error=error), code
        flash("Password updated. Sign in with the new password.", "success")
        return redirect(url_for("auth.login"))
    status = reset_token_status(token)
    if status == "invalid":
        return render_template(
            "auth/reset_password.html",
            error="This reset link is invalid or has expired.",
            hide_form=True,
        ), 400
    if status == "inactive":
        return render_template(
            "auth/reset_password.html",
            error="This account is deactivated.",
            hide_form=True,
        ), 403
    return render_template("auth/reset_password.html", error=None, hide_form=False)


def safe_next(value: str | None) -> str:
    if not value:
        return url_for("main.home")
    parsed = urlparse(value)
    if parsed.scheme or parsed.netloc:
        if parsed.netloc and parsed.netloc != request.host:
            return url_for("main.home")
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
    else:
        path = value
    if not path.startswith("/") or path.startswith("//"):
        return url_for("main.home")
    return path
