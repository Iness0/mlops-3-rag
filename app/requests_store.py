import hashlib
import os
import uuid

import httpx
import psycopg
from psycopg.types.json import Jsonb

from app.database import connect


class RequestConflict(Exception):
    pass


def begin(identity, conversation_id, key, text, config_version):
    digest = hashlib.sha256((str(conversation_id) + "\0" + text).encode()).hexdigest()
    with connect() as db:
        owner = db.execute("SELECT 1 FROM conversations WHERE id = %s AND user_id = %s AND tenant_id = %s FOR UPDATE",
                           (conversation_id, identity["user_id"], identity["tenant_id"])).fetchone()
        if not owner:
            return None
        previous = db.execute("SELECT id, input_hash, state, response FROM requests WHERE user_id = %s AND idempotency_key = %s",
                              (identity["user_id"], key)).fetchone()
        if previous:
            if previous[1] != digest:
                raise RequestConflict("Idempotency key already used with different content")
            return {"id": str(previous[0]), "state": previous[2], "response": previous[3], "replayed": True}
        if db.execute("SELECT 1 FROM requests WHERE conversation_id = %s AND state = 'running'", (conversation_id,)).fetchone():
            raise RequestConflict("Conversation already has a running request")
        request_id = uuid.uuid4()
        try:
            db.execute("""INSERT INTO requests (id, conversation_id, user_id, idempotency_key, input_hash, state, config_version, user_text)
                          VALUES (%s, %s, %s, %s, %s, 'running', %s, %s)""",
                       (request_id, conversation_id, identity["user_id"], key, digest, config_version, text))
        except psycopg.errors.UniqueViolation as exc:
            raise RequestConflict("Concurrent request or idempotency key conflict") from exc
    return {"id": str(request_id), "state": "running", "response": None, "replayed": False}


def finish(request_id, state, response=None, error=None):
    with connect() as db:
        request = db.execute("""UPDATE requests SET state = %s, response = %s, error = %s
                                WHERE id = %s AND state = 'running' RETURNING conversation_id, user_text""",
                             (state, response, error, request_id)).fetchone()
        if request and state == "completed":
            for role, content in (("user", request[1]), ("assistant", response)):
                db.execute("INSERT INTO messages (id, conversation_id, role, content) VALUES (%s, %s, %s, %s)",
                           (uuid.uuid4(), request[0], role, content))


def propose(identity, conversation_id, payload):
    proposal_id = uuid.uuid4()
    with connect() as db:
        owner = db.execute("SELECT 1 FROM conversations WHERE id = %s AND user_id = %s AND tenant_id = %s FOR UPDATE",
                           (conversation_id, identity["user_id"], identity["tenant_id"])).fetchone()
        if not owner:
            raise RequestConflict("Conversation not found")
        db.execute("""UPDATE ticket_proposals SET superseded = true WHERE conversation_id = %s
                      AND user_id = %s AND tenant_id = %s AND ticket_json IS NULL""",
                   (conversation_id, identity["user_id"], identity["tenant_id"]))
        db.execute("""INSERT INTO ticket_proposals (id, user_id, tenant_id, conversation_id, service_id, subject, description, priority)
                      VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                   (proposal_id, identity["user_id"], identity["tenant_id"], conversation_id,
                    payload["service_id"], payload["subject"], payload["description"], payload["priority"]))
    return {"proposal_id": str(proposal_id), **payload, "status": "awaiting_confirmation"}


def confirm(identity, proposal_id, authorization):
    with connect() as db:
        row = db.execute("""SELECT service_id, subject, description, priority, ticket_json FROM ticket_proposals
                            WHERE id = %s AND user_id = %s AND tenant_id = %s AND NOT superseded FOR UPDATE""",
                         (proposal_id, identity["user_id"], identity["tenant_id"])).fetchone()
        if not row:
            return None
        if row[4] is not None:
            return row[4]
        payload = dict(zip(("service_id", "subject", "description", "priority"), row[:4], strict=True))
        with httpx.Client(timeout=10) as client:
            response = client.post(os.getenv("DOMAIN_BASE_URL", "http://domain:8001").rstrip("/") + "/tickets", json=payload,
                                   headers={"Authorization": authorization, "Idempotency-Key": f"proposal:{proposal_id}"})
            response.raise_for_status()
            ticket = response.json()
        db.execute("UPDATE ticket_proposals SET ticket_json = %s WHERE id = %s", (Jsonb(ticket), proposal_id))
        return ticket
