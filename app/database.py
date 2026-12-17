import os
from contextlib import contextmanager
from threading import Lock

from sqlalchemy import DDL, URL, create_engine, func, inspect, select

from app.ddl import AddColumn
from app.schema import metadata

_engines = {}
_engine_lock = Lock()


def database_url(database=None):
    return URL.create("postgresql+psycopg", host=os.getenv("PGHOST", "postgres"),
        port=int(os.getenv("PGPORT", "5432")), database=database or os.getenv("PGDATABASE", "nimbusdesk"),
        username=os.getenv("PGUSER", "nimbusdesk"), password=os.getenv("PGPASSWORD", ""))


def engine(database=None):
    url = database_url(database)
    with _engine_lock:
        if url not in _engines:
            _engines[url] = create_engine(url, pool_size=4, max_overflow=0, pool_timeout=5,
                pool_pre_ping=True, connect_args={"connect_timeout":5,
                    "options":"-c statement_timeout=15000 -c lock_timeout=5000"})
        return _engines[url]


@contextmanager
def connect(database=None):
    with engine(database).begin() as connection:
        yield connection


def dispose_database(database):
    with _engine_lock:
        existing = _engines.pop(database_url(database), None)
    if existing is not None:
        existing.dispose()


def initialize(connection):
    connection.execute(select(func.pg_advisory_xact_lock(28121992)))
    connection.execute(DDL("CREATE EXTENSION IF NOT EXISTS vector"))
    metadata.create_all(connection)
    # Additive upgrade of databases created by earlier homework versions.
    inspector = inspect(connection)
    for table in metadata.sorted_tables:
        existing = {column["name"] for column in inspector.get_columns(table.name)}
        for column in table.columns:
            if column.name not in existing:
                connection.execute(AddColumn(table, column))
        for index in table.indexes:
            index.create(connection, checkfirst=True)
