import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    from fastapi.testclient import TestClient
    from domain_service import main
    from domain_service.store import Store
except ImportError:
    TestClient = None


@unittest.skipIf(TestClient is None, "FastAPI test dependencies are not installed")
class DomainHttpTests(unittest.TestCase):
    def test_authentication_access_and_idempotency(self):
        fixture = Path(__file__).resolve().parents[1] / "data" / "service_state.json"
        with tempfile.TemporaryDirectory() as temp:
            settings = {"DOMAIN_FIXTURE": str(fixture), "TOKEN_ALICE": "alice-test-token",
                        "TOKEN_BORIS": "boris-test-token", "TOKEN_ANTON": "", "TOKEN_OLGA": ""}
            with patch.dict(os.environ, settings), patch.object(main, "store", Store(str(Path(temp) / "state.db"))):
                with TestClient(main.app) as client:
                    payload = {"service_id": "upload", "subject": "Problem", "description": "Cannot upload"}
                    headers = {"Authorization": "Bearer alice-test-token", "Idempotency-Key": "request-1"}
                    self.assertEqual(client.get("/account").status_code, 401)
                    first = client.post("/tickets", json=payload, headers=headers)
                    repeated = client.post("/tickets", json=payload, headers=headers)
                    self.assertEqual((first.status_code, repeated.status_code), (201, 200))
                    self.assertEqual(first.json(), repeated.json())
                    changed = client.post("/tickets", json=dict(payload, subject="Changed"), headers=headers)
                    self.assertEqual(changed.status_code, 409)
                    other = client.get(f"/tickets/{first.json()['ticket_id']}",
                                       headers={"Authorization": "Bearer boris-test-token"})
                    self.assertEqual(other.status_code, 404)

    def test_post_commit_failure_then_retry_creates_one_ticket(self):
        fixture = Path(__file__).resolve().parents[1] / "data" / "service_state.json"
        with tempfile.TemporaryDirectory() as temp:
            settings = {"DOMAIN_FIXTURE": str(fixture), "TOKEN_ALICE": "alice-test-token", "TOKEN_BORIS": "",
                        "TOKEN_ANTON": "", "TOKEN_OLGA": "", "FAULT_POST_COMMIT_ERROR_ONCE": "1"}
            with patch.dict(os.environ, settings), patch.object(main, "store", Store(str(Path(temp) / "state.db"))):
                with TestClient(main.app) as client:
                    payload = {"service_id": "upload", "subject": "Problem", "description": "Cannot upload"}
                    headers = {"Authorization": "Bearer alice-test-token", "Idempotency-Key": "request-1"}
                    first = client.post("/tickets", json=payload, headers=headers)
                    second = client.post("/tickets", json=payload, headers=headers)
                    third = client.post("/tickets", json=payload, headers=headers)
                    self.assertEqual((first.status_code, second.status_code, third.status_code), (503, 200, 200))
                    self.assertEqual(second.json(), third.json())


if __name__ == "__main__":
    unittest.main()
