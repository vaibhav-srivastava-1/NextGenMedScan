import pytest

from app import create_app
from app.config import FOOTER_TEXT, ProductionConfig, TestConfig


def test_footer_text_is_the_research_line():
    assert FOOTER_TEXT == "CAP679 research prototype · Not a medical device"


def test_test_config_limits_and_bcrypt_cost(app):
    assert app.config["MAX_CONTENT_LENGTH"] == 10 * 1024 * 1024
    assert app.config["BCRYPT_ROUNDS"] == 12
    assert app.config["APP_NAME"] == "MedScan AI"
    assert app.config["DATABASE_URL"] == "sqlite:///:memory:"
    assert "not a medical diagnosis" in app.config["AI_DISCLAIMER"]


def test_production_refuses_missing_secret(monkeypatch):
    monkeypatch.delenv("SECRET_KEY", raising=False)
    monkeypatch.setenv("DATABASE_URL", "mysql+pymysql://medscan:secret@localhost:3306/medscan")
    with pytest.raises(RuntimeError, match="SECRET_KEY"):
        create_app(ProductionConfig)


def test_production_refuses_sqlite(monkeypatch):
    monkeypatch.setenv("SECRET_KEY", "a-real-production-secret")
    monkeypatch.setenv("DATABASE_URL", "sqlite:///instance/medscan.db")
    with pytest.raises(RuntimeError, match="MySQL"):
        create_app(ProductionConfig)


def test_app_uses_passed_config_object():
    application = create_app(TestConfig)
    assert application.config["TESTING"] is True
    application.extensions["engine"].dispose()
