"""SQLAlchemy 2.0 session and Flask-Login. No Flask-SQLAlchemy wrapper."""

from __future__ import annotations

from flask_login import LoginManager
from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, scoped_session, sessionmaker
from sqlalchemy.pool import StaticPool

login_manager = LoginManager()
login_manager.login_view = "auth.login"


class Base(DeclarativeBase):
    pass


def _engine_for(url: str):
    kwargs = {"future": True, "pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
        kwargs["pool_pre_ping"] = False
        if url in {"sqlite://", "sqlite:///:memory:"} or url.endswith(":memory:"):
            kwargs["poolclass"] = StaticPool
    engine = create_engine(url, **kwargs)
    if url.startswith("sqlite"):

        @event.listens_for(engine, "connect")
        def _enable_foreign_keys(dbapi_connection, _record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


def init_extensions(app) -> None:
    engine = _engine_for(app.config["DATABASE_URL"])
    factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    session = scoped_session(factory)
    app.extensions["engine"] = engine
    app.extensions["db_session"] = session

    @app.teardown_appcontext
    def _remove_session(_exc=None):
        session.remove()

    login_manager.init_app(app)

    @login_manager.user_loader
    def load_user(user_id: str):
        from app.models import User

        try:
            key = int(user_id)
        except (TypeError, ValueError):
            return None
        return session.get(User, key)


def _add_calibrated_column(engine) -> None:
    from sqlalchemy import inspect, text

    inspector = inspect(engine)
    if "predictions" not in inspector.get_table_names():
        return
    columns = {column["name"] for column in inspector.get_columns("predictions")}
    if "calibrated" in columns:
        return
    with engine.begin() as connection:
        connection.execute(
            text("ALTER TABLE predictions ADD COLUMN calibrated BOOLEAN NOT NULL DEFAULT 0")
        )


def get_session():
    from flask import current_app

    return current_app.extensions["db_session"]


def init_db(app=None) -> None:
    from flask import current_app

    from app import models  # noqa: F401  (register tables)

    target = app or current_app
    engine = target.extensions["engine"]
    Base.metadata.create_all(engine)
    _add_calibrated_column(engine)
