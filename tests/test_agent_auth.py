import os
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException

from app.auth import authenticate, validate_tokens

FIXTURE = Path(__file__).resolve().parents[1] / "data" / "service_state.json"


class AgentAuthTests(unittest.TestCase):
    def test_identity_is_taken_from_token(self):
        env = {"DOMAIN_FIXTURE": str(FIXTURE), "TOKEN_ALICE": "alice-token", "TOKEN_BORIS": "boris-token"}
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(authenticate("Bearer alice-token")["tenant_id"], "aurora")
            self.assertEqual(authenticate("Bearer boris-token")["tenant_id"], "borealis")
            with self.assertRaises(HTTPException):
                authenticate("Bearer wrong-token")

    def test_duplicate_tokens_rejected(self):
        with patch.dict(os.environ, {"TOKEN_ALICE": "same", "TOKEN_BORIS": "same"}, clear=True):
            with self.assertRaises(RuntimeError):
                validate_tokens()


if __name__ == "__main__":
    unittest.main()
