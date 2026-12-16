import hashlib
import json
import sqlite3
import uuid
from contextlib import closing
from pathlib import Path


class IdempotencyConflict(Exception):
    pass


class Store:
    def __init__(self, path: str):
        self.path = path

    def connect(self):
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def seed(self, fixture: Path):
        data = json.loads(fixture.read_text(encoding="utf-8"))
        with closing(self.connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS identities (
                    user_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, role TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS accounts (tenant_id TEXT PRIMARY KEY, data TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS service_statuses (
                    service_id TEXT NOT NULL, region TEXT NOT NULL, data TEXT NOT NULL,
                    PRIMARY KEY (service_id, region)
                );
                CREATE TABLE IF NOT EXISTS tickets (
                    ticket_id TEXT PRIMARY KEY, user_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL, data TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS idempotency (
                    user_id TEXT NOT NULL, key TEXT NOT NULL, payload_hash TEXT NOT NULL,
                    ticket_id TEXT NOT NULL, PRIMARY KEY (user_id, key)
                );
                CREATE TABLE IF NOT EXISTS injected_faults (name TEXT PRIMARY KEY);
            """)
            for identity in data["identities"]:
                db.execute("INSERT OR IGNORE INTO identities VALUES (?, ?, ?)",
                           (identity["user_id"], identity["tenant_id"], identity["role"]))
            for account in data["accounts"]:
                db.execute("INSERT OR IGNORE INTO accounts VALUES (?, ?)",
                           (account["tenant_id"], json.dumps(account, ensure_ascii=False)))
            for status in data["service_statuses"]:
                db.execute("INSERT OR IGNORE INTO service_statuses VALUES (?, ?, ?)",
                           (status["service_id"], status["region"], json.dumps(status, ensure_ascii=False)))
            for ticket in data["tickets"]:
                db.execute("INSERT OR IGNORE INTO tickets VALUES (?, ?, ?, ?)",
                           (ticket["ticket_id"], ticket["user_id"], ticket["tenant_id"],
                            json.dumps(ticket, ensure_ascii=False)))

    def identity(self, user_id):
        with closing(self.connect()) as db:
            row = db.execute("SELECT * FROM identities WHERE user_id = ?", (user_id,)).fetchone()
            return dict(row) if row else None

    def account(self, identity):
        with closing(self.connect()) as db:
            row = db.execute("SELECT data FROM accounts WHERE tenant_id = ?", (identity["tenant_id"],)).fetchone()
            return json.loads(row["data"]) if row else None

    def status(self, identity, service_id):
        account = self.account(identity)
        if not account:
            return None
        with closing(self.connect()) as db:
            row = db.execute("SELECT data FROM service_statuses WHERE service_id = ? AND region = ?",
                             (service_id, account["region"])).fetchone()
            return json.loads(row["data"]) if row else None

    def ticket(self, identity, ticket_id):
        with closing(self.connect()) as db:
            row = db.execute("SELECT * FROM tickets WHERE ticket_id = ? AND tenant_id = ?",
                             (ticket_id, identity["tenant_id"])).fetchone()
            if not row or (identity["role"] != "operator" and row["user_id"] != identity["user_id"]):
                return None
            return json.loads(row["data"])

    def create_ticket(self, identity, key, payload):
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        digest = hashlib.sha256(canonical.encode()).hexdigest()
        with closing(self.connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT payload_hash, ticket_id FROM idempotency WHERE user_id = ? AND key = ?",
                                  (identity["user_id"], key)).fetchone()
            if existing:
                if existing["payload_hash"] != digest:
                    raise IdempotencyConflict
                ticket = db.execute("SELECT data FROM tickets WHERE ticket_id = ?", (existing["ticket_id"],)).fetchone()
                return json.loads(ticket["data"]), False
            ticket = dict(payload, ticket_id=f"T-{uuid.uuid4().hex}", user_id=identity["user_id"],
                          tenant_id=identity["tenant_id"], status="open")
            db.execute("INSERT INTO tickets VALUES (?, ?, ?, ?)",
                       (ticket["ticket_id"], identity["user_id"], identity["tenant_id"],
                        json.dumps(ticket, ensure_ascii=False)))
            db.execute("INSERT INTO idempotency VALUES (?, ?, ?, ?)",
                       (identity["user_id"], key, digest, ticket["ticket_id"]))
            db.commit()
            return ticket, True

    def consume_fault_once(self, name):
        with closing(self.connect()) as db, db:
            cursor = db.execute("INSERT OR IGNORE INTO injected_faults (name) VALUES (?)", (name,))
            return cursor.rowcount == 1
