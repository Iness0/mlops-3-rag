import hashlib
import json
import uuid
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import URL, create_engine, event, select
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.pool import StaticPool

from domain_service.schema import accounts, identities, idempotency, injected_faults, metadata, service_statuses, tickets


class IdempotencyConflict(Exception):
    pass


class Store:
    def __init__(self, path: str):
        self.path = path
        self.engine = create_engine(URL.create("sqlite+pysqlite",database=path),
            connect_args={"timeout":10,"check_same_thread":False},
            **({"poolclass":StaticPool} if path == ":memory:" else {}))
        @event.listens_for(self.engine,"connect")
        def configure(dbapi_connection, connection_record):
            dbapi_connection.isolation_level = None
        @event.listens_for(self.engine,"begin")
        def begin(connection):
            # SQLite transaction control, not a business query. Acquire the write
            # reservation BEFORE looking up an idempotency key.
            connection.exec_driver_sql("BEGIN IMMEDIATE" if connection.get_execution_options().get("sqlite_write") else "BEGIN")

    @contextmanager
    def connect(self, *, write=False):
        with self.engine.connect().execution_options(sqlite_write=write) as db:
            with db.begin():
                yield db

    def close(self):
        self.engine.dispose()

    def seed(self, fixture: Path):
        data = json.loads(fixture.read_text(encoding="utf-8"))
        with self.connect(write=True) as db:
            metadata.create_all(db)
            for identity in data["identities"]:
                db.execute(insert(identities).values(**{key:identity[key] for key in ("user_id","tenant_id","role")}).on_conflict_do_nothing())
            for account in data["accounts"]:
                db.execute(insert(accounts).values(tenant_id=account["tenant_id"],data=account).on_conflict_do_nothing())
            for status in data["service_statuses"]:
                db.execute(insert(service_statuses).values(service_id=status["service_id"],region=status["region"],data=status).on_conflict_do_nothing())
            for ticket in data["tickets"]:
                db.execute(insert(tickets).values(ticket_id=ticket["ticket_id"],user_id=ticket["user_id"],
                    tenant_id=ticket["tenant_id"],data=ticket).on_conflict_do_nothing())

    def identity(self, user_id):
        with self.connect() as db:
            row = db.execute(select(identities).where(identities.c.user_id == user_id)).mappings().first()
            return dict(row) if row is not None else None

    def account(self, identity):
        with self.connect() as db:
            return db.execute(select(accounts.c.data).where(accounts.c.tenant_id == identity["tenant_id"])).scalar_one_or_none()

    def status(self, identity, service_id):
        statement = select(service_statuses.c.data).join(accounts,
            accounts.c.data["region"].as_string() == service_statuses.c.region).where(
            accounts.c.tenant_id == identity["tenant_id"],service_statuses.c.service_id == service_id)
        with self.connect() as db:
            return db.execute(statement).scalar_one_or_none()

    def ticket(self, identity, ticket_id):
        statement = select(tickets.c.data).where(tickets.c.ticket_id == ticket_id,tickets.c.tenant_id == identity["tenant_id"])
        if identity["role"] != "operator":
            statement = statement.where(tickets.c.user_id == identity["user_id"])
        with self.connect() as db:
            return db.execute(statement).scalar_one_or_none()

    def create_ticket(self, identity, key, payload):
        digest = hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
        with self.connect(write=True) as db:
            existing = db.execute(select(idempotency.c.payload_hash,idempotency.c.ticket_id).where(
                idempotency.c.user_id == identity["user_id"],idempotency.c.key == key)).first()
            if existing is not None:
                if existing.payload_hash != digest:
                    raise IdempotencyConflict
                return db.execute(select(tickets.c.data).where(tickets.c.ticket_id == existing.ticket_id)).scalar_one(), False
            ticket = dict(payload,ticket_id=f"T-{uuid.uuid4().hex}",user_id=identity["user_id"],tenant_id=identity["tenant_id"],status="open")
            db.execute(insert(tickets).values(ticket_id=ticket["ticket_id"],user_id=identity["user_id"],tenant_id=identity["tenant_id"],data=ticket))
            db.execute(insert(idempotency).values(user_id=identity["user_id"],key=key,payload_hash=digest,ticket_id=ticket["ticket_id"]))
            return ticket, True

    def consume_fault_once(self, name):
        with self.connect(write=True) as db:
            return db.execute(insert(injected_faults).values(name=name).on_conflict_do_nothing()).rowcount == 1

    def snapshot(self):
        with self.connect() as db:
            return list(db.execute(select(tickets.c.data).order_by(tickets.c.ticket_id)).scalars())
