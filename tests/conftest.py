import os
from pathlib import Path
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine
from sqlalchemy.schema import CreateSchema, DropSchema

from app.database import database_url


@pytest.fixture
def postgres_engine(monkeypatch):
    test_url = os.environ.get("TEST_DATABASE_URL")
    if not test_url:
        pytest.skip("Set TEST_DATABASE_URL to run the PostgreSQL integration checks")

    monkeypatch.setenv("DATABASE_URL", test_url)
    base_url = database_url()
    admin = create_engine(base_url)
    schema = f"pramaan_test_{uuid4().hex}"
    with admin.begin() as connection:
        connection.execute(CreateSchema(schema))

    url = base_url.update_query_dict({"options": f"-csearch_path={schema}"})
    monkeypatch.setenv("DATABASE_URL", url.render_as_string(hide_password=False))
    engine = create_engine(url)
    try:
        config = Config(Path(__file__).resolve().parents[1] / "alembic.ini")
        command.upgrade(config, "head")
        yield engine
    finally:
        engine.dispose()
        with admin.begin() as connection:
            connection.execute(DropSchema(schema, cascade=True))
        admin.dispose()
