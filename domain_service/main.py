import hmac
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from fastapi import Depends, FastAPI, Header, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field

from domain_service.store import IdempotencyConflict, Store

store = Store(os.environ.get("DOMAIN_DB_PATH", "/data/domain.sqlite3"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    tokens = [os.getenv(f"TOKEN_{user}", "") for user in ("ALICE", "ANTON", "OLGA", "BORIS")]
    configured_tokens = [token for token in tokens if token]
    if len(configured_tokens) != len(set(configured_tokens)):
        raise RuntimeError("Identity tokens must be distinct")
    Path(store.path).parent.mkdir(parents=True, exist_ok=True)
    store.seed(Path(os.environ.get("DOMAIN_FIXTURE", "/app/data/service_state.json")))
    yield


app = FastAPI(title="NimbusDesk domain service", lifespan=lifespan)


def authenticate(authorization: Annotated[str | None, Header()] = None):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Missing bearer token")
    token = authorization[7:]
    for user in ("alice", "anton", "olga", "boris"):
        expected = os.getenv(f"TOKEN_{user.upper()}", "")
        if expected and hmac.compare_digest(token, expected):
            identity = store.identity(user)
            if identity:
                return identity
    raise HTTPException(401, "Invalid bearer token")


class TicketInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    service_id: Literal["upload", "auth", "search"]
    subject: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=5000)
    priority: Literal["low", "normal", "high"] = "normal"


@app.get("/health/live")
def liveness():
    return {"status": "alive"}


@app.get("/account")
def account(identity: Annotated[dict, Depends(authenticate)]):
    result = store.account(identity)
    if not result:
        raise HTTPException(404, "Account not found")
    return result


@app.get("/services/{service_id}")
def service_status(service_id: Literal["upload", "auth", "search"], identity: Annotated[dict, Depends(authenticate)]):
    result = store.status(identity, service_id)
    if not result:
        raise HTTPException(404, "Service status not found")
    return result


@app.get("/tickets/{ticket_id}")
def get_ticket(ticket_id: str, identity: Annotated[dict, Depends(authenticate)]):
    result = store.ticket(identity, ticket_id)
    if not result:
        raise HTTPException(404, "Ticket not found")
    return result


@app.post("/tickets", status_code=201)
def create_ticket(payload: TicketInput, response: Response, identity: Annotated[dict, Depends(authenticate)],
                  idempotency_key: Annotated[str, Header(min_length=1, max_length=200)]):
    try:
        ticket, created = store.create_ticket(identity, idempotency_key, payload.model_dump())
    except IdempotencyConflict:
        raise HTTPException(409, "Idempotency key already used with different content")
    if created and os.getenv("FAULT_POST_COMMIT_ERROR_ONCE") == "1" and store.consume_fault_once("post_commit_error"):
        raise HTTPException(503, "Injected failure after the ticket was committed")
    if not created:
        response.status_code = 200
    return ticket
