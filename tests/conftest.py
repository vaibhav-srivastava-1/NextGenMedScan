import pytest

from app import create_app
from app.config import TestConfig
from app.extensions import Base, init_db


@pytest.fixture
def app():
    application = create_app(TestConfig)
    with application.app_context():
        init_db(application)
        yield application
        application.extensions["db_session"].remove()
        Base.metadata.drop_all(application.extensions["engine"])
        application.extensions["engine"].dispose()


@pytest.fixture
def session(app):
    return app.extensions["db_session"]


@pytest.fixture
def client(app):
    return app.test_client()
