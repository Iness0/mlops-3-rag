import os
from unittest.mock import patch
from app.telemetry import snapshot

class TestSnapshotTests:

    def test_context_retains_evidence_but_redacts_credentials(self):
        with patch.dict(os.environ, {'TOKEN_ALICE': 'opaque-secret', 'OPENROUTER_API_KEY': 'key-secret'}):
            result = snapshot({'text': 'upload_limits v2 opaque-secret key-secret Bearer other-secret'})
        assert 'upload_limits v2' in result
        for secret in ('opaque-secret', 'key-secret', 'other-secret'):
            assert secret not in result
