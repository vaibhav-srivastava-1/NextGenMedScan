"""MedScan AI application factory."""

from __future__ import annotations

import os
import secrets
from pathlib import Path

from flask import Flask, render_template, session, request, abort

from app.config import BASE_DIR, Config, is_mysql_url
from app.extensions import init_db, init_extensions, login_manager


def create_app(config_object=None) -> Flask:
    app = Flask(__name__)
    app.config.from_object(config_object or Config)
    if app.config.get("REQUIRE_PRODUCTION_SECRETS"):
        _enforce_production_secrets(app)
    _ensure_runtime_dirs(app)
    init_extensions(app)
    init_db(app)
    login_manager.login_message = "Sign in to continue."
    _register_blueprints(app)
    _register_handlers(app)
    if not app.config.get("TESTING"):
        from app.auth.seed import seed_admin

        with app.app_context():
            seed_admin(app)
    return app


def _register_blueprints(app: Flask) -> None:
    from app.admin.routes import admin_bp
    from app.auth.routes import auth_bp
    from app.main.routes import main_bp
    from app.records.routes import records_bp
    from app.reports.routes import reports_bp
    from app.scans.routes import scans_bp

    app.register_blueprint(main_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(records_bp)
    app.register_blueprint(admin_bp)
    app.register_blueprint(scans_bp)
    app.register_blueprint(reports_bp)


def _register_handlers(app: Flask) -> None:
    @app.before_request
    def csrf_guard():
        if request.method in {"POST", "PUT", "PATCH", "DELETE"} and app.config.get("WTF_CSRF_ENABLED", True):
            expected = session.get("csrf_token")
            supplied = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token")
            if not expected or not supplied or not secrets.compare_digest(expected, supplied):
                abort(400)

    @app.context_processor
    def inject_shell():
        if "csrf_token" not in session:
            session["csrf_token"] = secrets.token_urlsafe(32)
        return {
            "footer_text": app.config["FOOTER_TEXT"],
            "app_name": app.config["APP_NAME"],
            "ai_disclaimer": app.config["AI_DISCLAIMER"],
            "uncertainty_threshold": app.config["UNCERTAINTY_THRESHOLD"],
            "csrf_token": session["csrf_token"],
        }

    @app.errorhandler(403)
    def forbidden(_error):
        return render_template("errors/403.html"), 403

    @app.errorhandler(404)
    def missing(_error):
        return render_template("errors/404.html"), 404

    @app.errorhandler(413)
    def too_large(_error):
        return render_template("errors/413.html"), 413


def _enforce_production_secrets(app: Flask) -> None:
    secret = os.environ.get("SECRET_KEY", "")
    database_url = os.environ.get("DATABASE_URL", "")
    if not secret or secret == "dev-only-not-for-production":
        raise RuntimeError("SECRET_KEY must be set in the environment for production.")
    if not is_mysql_url(database_url):
        raise RuntimeError("Production DATABASE_URL must be a MySQL URL.")
    app.config["SECRET_KEY"] = secret
    app.config["DATABASE_URL"] = database_url


def _ensure_runtime_dirs(app: Flask) -> None:
    Path(app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)
    Path(app.config["REPORT_FOLDER"]).mkdir(parents=True, exist_ok=True)
    url = app.config["DATABASE_URL"]
    if not url.startswith("sqlite:///") or url.endswith(":memory:"):
        return
    raw = url[len("sqlite:///") :]
    db_path = Path(raw)
    if not db_path.is_absolute():
        db_path = BASE_DIR / db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)
