from functools import wraps
import json
from pathlib import Path

from flask import Blueprint, abort, flash, redirect, render_template, request, url_for, current_app
from flask_login import current_user

from app.admin.service import AdminActionError, delete_user, list_users, set_active
from app.audit import record_audit

admin_bp = Blueprint("admin", __name__)


def admin_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not current_user.is_authenticated:
            return redirect(url_for("auth.login", next=request.path))
        if current_user.role != "admin":
            abort(403)
        return view(*args, **kwargs)

    return wrapped


@admin_bp.get("/admin")
@admin_required
def index():
    path = Path(current_app.config["METRICS_PATH"])
    metrics = None
    if path.is_file():
        try:
            metrics = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metrics = None
    return render_template("admin/index.html", users=list_users(), metrics=metrics)


@admin_bp.post("/admin/users/<int:user_id>/activate")
@admin_required
def activate(user_id: int):
    return _act(lambda: set_active(user_id, True), "User activated.")


@admin_bp.post("/admin/users/<int:user_id>/deactivate")
@admin_required
def deactivate(user_id: int):
    return _act(lambda: set_active(user_id, False), "User deactivated.")


@admin_bp.post("/admin/users/<int:user_id>/delete")
@admin_required
def delete(user_id: int):
    return _act(lambda: delete_user(user_id), "User deleted.")


def _act(operation, success: str):
    try:
        operation()
    except AdminActionError as exc:
        flash(str(exc), "danger")
    else:
        current_app.logger.info("audit admin_action user_id=%s action=%s", current_user.id, success)
        record_audit("admin_action", current_user.id, success)
        flash(success, "success")
    return redirect(url_for("admin.index"))
