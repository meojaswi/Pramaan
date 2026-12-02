import os

from alembic import context
from dotenv import load_dotenv
from sqlalchemy import create_engine, make_url, pool


load_dotenv()

database_url = os.environ.get("DATABASE_URL")
if not database_url:
    raise RuntimeError("Set DATABASE_URL in your environment or .env before running migrations.")

url = make_url(database_url)
if url.drivername not in {"postgresql", "postgresql+psycopg"}:
    raise RuntimeError("Migrations require a PostgreSQL DATABASE_URL using psycopg.")
url = url.set(drivername="postgresql+psycopg")

if context.is_offline_mode():
    context.configure(url=url, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    engine = create_engine(url, poolclass=pool.NullPool)
    with engine.connect() as connection:
        context.configure(connection=connection)
        with context.begin_transaction():
            context.run_migrations()
