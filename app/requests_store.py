import hashlib
import os
import uuid

import httpx
from pydantic import ValidationError
from sqlalchemy import insert, select, update
from sqlalchemy.exc import IntegrityError

from app.contracts import TicketResult
from app.conversations import owned_conversation
from app.database import connect
from app.schema import conversations, messages, requests, ticket_proposals


class RequestConflict(Exception):
    pass


def begin(identity, conversation_id, key, text, config_version, service_id=None):
    binding = str(conversation_id) + "\0" + text
    if service_id is not None:
        binding += "\0service:" + service_id
    digest = hashlib.sha256(binding.encode()).hexdigest()
    with connect() as db:
        owner = db.execute(select(conversations.c.id).where(*owned_conversation(identity, conversation_id)).with_for_update()).first()
        if owner is None:
            return None
        previous = db.execute(select(requests.c.id, requests.c.input_hash, requests.c.state, requests.c.response, requests.c.config_version)
            .where(requests.c.user_id == identity["user_id"], requests.c.idempotency_key == key)).first()
        if previous is not None:
            if previous.input_hash != digest:
                raise RequestConflict("Idempotency key already used with different content")
            return {"id":str(previous.id), "state":previous.state, "response":previous.response,
                    "config_version":previous.config_version, "replayed":True}
        if db.execute(select(requests.c.id).where(requests.c.conversation_id == conversation_id, requests.c.state == "running")).first():
            raise RequestConflict("Conversation already has a running request")
        request_id = uuid.uuid4()
        try:
            db.execute(insert(requests).values(id=request_id, conversation_id=conversation_id, user_id=identity["user_id"],
                idempotency_key=key, input_hash=digest, state="running", config_version=config_version, user_text=text))
        except IntegrityError as exc:
            if getattr(exc.orig, "sqlstate", None) != "23505":
                raise
            raise RequestConflict("Concurrent request or idempotency key conflict") from exc
    return {"id":str(request_id), "state":"running", "response":None, "replayed":False}


def finish(request_id, state, response=None, error=None):
    with connect() as db:
        request = db.execute(update(requests).where(requests.c.id == request_id, requests.c.state == "running")
            .values(state=state, response=response, error=error).returning(requests.c.conversation_id, requests.c.user_text)).first()
        if request is not None and state == "completed":
            db.execute(insert(messages), [{"id":uuid.uuid4(), "conversation_id":request.conversation_id,
                "role":role, "content":content} for role,content in (("user",request.user_text),("assistant",response))])


def proposal_owner(identity):
    return (ticket_proposals.c.user_id == identity["user_id"], ticket_proposals.c.tenant_id == identity["tenant_id"])


def propose(identity, conversation_id, payload):
    proposal_id = uuid.uuid4()
    with connect() as db:
        if db.execute(select(conversations.c.id).where(*owned_conversation(identity, conversation_id)).with_for_update()).first() is None:
            raise RequestConflict("Conversation not found")
        db.execute(update(ticket_proposals).where(ticket_proposals.c.conversation_id == conversation_id,
            *proposal_owner(identity), ticket_proposals.c.ticket_json.is_(None)).values(superseded=True))
        db.execute(insert(ticket_proposals).values(id=proposal_id, user_id=identity["user_id"], tenant_id=identity["tenant_id"],
            conversation_id=conversation_id, **{key:payload[key] for key in ("service_id","subject","description","priority")}))
    return {"proposal_id":str(proposal_id), **payload, "status":"awaiting_confirmation"}


def latest_action(identity, conversation_id):
    with connect() as db:
        row = db.execute(select(ticket_proposals.c.id, ticket_proposals.c.service_id, ticket_proposals.c.subject,
            ticket_proposals.c.description, ticket_proposals.c.priority, ticket_proposals.c.ticket_json)
            .where(ticket_proposals.c.conversation_id == conversation_id, *proposal_owner(identity),
                   ticket_proposals.c.superseded.is_(False))
            .order_by(ticket_proposals.c.created_at.desc(), ticket_proposals.c.id.desc()).limit(1)).first()
    if row is None:
        return None
    return dict(zip(("proposal_id","service_id","subject","description","priority","ticket"), (str(row.id),*row[1:]), strict=True))


def invalidate_action(identity, proposal_id):
    with connect() as db:
        row = db.execute(update(ticket_proposals).where(ticket_proposals.c.id == proposal_id, *proposal_owner(identity),
            ticket_proposals.c.ticket_json.is_(None), ticket_proposals.c.superseded.is_(False))
            .values(superseded=True).returning(ticket_proposals.c.id)).first()
    return row is not None


def confirm(identity, proposal_id, authorization):
    with connect() as db:
        row = db.execute(select(ticket_proposals).where(ticket_proposals.c.id == proposal_id,
            *proposal_owner(identity), ticket_proposals.c.superseded.is_(False)).with_for_update()).mappings().first()
        if row is None:
            return None
        if row["ticket_json"] is not None:
            return row["ticket_json"]
        payload = {key:row[key] for key in ("service_id","subject","description","priority")}
        with httpx.Client(timeout=10) as client:
            response = client.post(os.getenv("DOMAIN_BASE_URL","http://domain:8001").rstrip("/") + "/tickets", json=payload,
                headers={"Authorization":authorization,"Idempotency-Key":f"proposal:{proposal_id}"})
            response.raise_for_status()
            try:
                ticket = TicketResult.model_validate(response.json()).model_dump()
            except (ValidationError, ValueError) as exc:
                raise httpx.HTTPError("Invalid ticket creation result") from exc
            expected = {**payload,"user_id":identity["user_id"],"tenant_id":identity["tenant_id"]}
            if any(ticket[key] != value for key,value in expected.items()):
                raise httpx.HTTPError("Ticket creation result does not match the confirmed proposal")
        db.execute(update(ticket_proposals).where(ticket_proposals.c.id == proposal_id).values(ticket_json=ticket))
    return ticket
