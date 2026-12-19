import os

from dotenv import load_dotenv
from sqlalchemy import URL, make_url


def database_url() -> URL:
    load_dotenv()
    value = os.environ.get("DATABASE_URL")
    if not value:
        raise RuntimeError("Set DATABASE_URL in your environment or .env.")

    url = make_url(value)
    if url.drivername not in {"postgresql", "postgresql+psycopg"}:
        raise RuntimeError("DATABASE_URL must identify a PostgreSQL database using psycopg.")
    return url.set(drivername="postgresql+psycopg")
