import hmac
import json
import os
from pathlib import Path

from fastapi import Header, HTTPException


def validate_tokens():
    tokens = [os.getenv(f"TOKEN_{user}", "") for user in ("ALICE", "ANTON", "OLGA", "BORIS")]
    configured = [token for token in tokens if token]
    if len(configured) != len(set(configured)):
        raise RuntimeError("Identity tokens must be distinct")


def authenticate(authorization: str | None = Header(default=None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Missing bearer token")
    token = authorization[7:]
    fixture = Path(os.getenv("DOMAIN_FIXTURE", "/app/data/service_state.json"))
    for identity in json.loads(fixture.read_text(encoding="utf-8"))["identities"]:
        expected = os.getenv(f"TOKEN_{identity['user_id'].upper()}", "")
        if expected and hmac.compare_digest(token, expected):
            return identity
    raise HTTPException(401, "Invalid bearer token")
