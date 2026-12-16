import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import conversations, memory, requests_store
from app.database import connect
from app.knowledge import seed, search


class TestEmbeddings:
    def embed(self, texts):
        for _ in texts:
            yield [1.0] + [0.0] * 383


class PostgresIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = TestEmbeddings()
        cls.data = Path("/app/data/knowledge.jsonl")
        seed(cls.data, cls.model)

    def test_index_idempotency_versions_and_access(self):
        seed(self.data, self.model)
        with connect() as db:
            docs = db.execute("SELECT count(*) FROM knowledge_documents").fetchone()[0]
            self.assertEqual(docs, 27)
        alice = {"user_id": "alice", "tenant_id": "aurora", "role": "user"}
        boris = {"user_id": "boris", "tenant_id": "borealis", "role": "user"}
        olga = {"user_id": "olga", "tenant_id": "aurora", "role": "operator"}
        for user in (alice, boris, olga):
            results = search("test", user, self.model, limit=20)
            for result in results:
                with connect() as db:
                    doc = db.execute("SELECT scope, tenant_id, status FROM knowledge_documents WHERE document_id = %s AND version = %s",
                                     (result["document_id"], result["version"])).fetchone()
                self.assertEqual(doc[2], "current")
                self.assertTrue(doc[0] == "public" or (doc[1] == user["tenant_id"] and
                                (doc[0] == "tenant" or user["role"] == "operator")))
        boosted = search("test", boris, self.model, limit=1, tenant_score_boost=0.15)
        self.assertEqual(boosted[0]["document_id"], "borealis_rules")
        original = json.loads(self.data.read_text(encoding="utf-8").splitlines()[0])
        updated = dict(original, version=original["version"] + 100, text="Updated test document")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fixture.jsonl"
            path.write_text(json.dumps(updated, ensure_ascii=False) + "\n", encoding="utf-8")
            seed(path, self.model)
        with connect() as db:
            versions = db.execute("SELECT version, status FROM knowledge_documents WHERE document_id = %s ORDER BY version",
                                  (original["document_id"],)).fetchall()
        self.assertIn((updated["version"], "current"), versions)
        self.assertIn((original["version"], "obsolete"), versions)

    def test_memory_lifecycle_and_isolation(self):
        alice = {"user_id": "alice", "tenant_id": "aurora"}
        anton = {"user_id": "anton", "tenant_id": "aurora"}
        saved = memory.save(alice, "Prefer Linux", self.model)
        self.assertEqual(len(memory.search(alice, "Linux", self.model)), 1)
        self.assertEqual(memory.search(anton, "Linux", self.model), [])
        self.assertIsNone(memory.save(anton, "Other", self.model, saved["id"]))
        updated = memory.save(alice, "Prefer Windows", self.model, saved["id"])
        self.assertEqual(updated["version"], 2)
        memory.rebuild(self.model)
        self.assertEqual(memory.search(alice, "Windows", self.model)[0]["content"], "Prefer Windows")
        self.assertTrue(memory.delete(alice, saved["id"]))
        with connect() as db:
            db.execute("INSERT INTO memory_vectors (memory_id, version, embedding) VALUES (%s, 2, %s::vector)",
                       (saved["id"], "[" + ",".join(["1"] + ["0"] * 383) + "]"))
        self.assertEqual(memory.search(alice, "Windows", self.model), [])
        memory.rebuild(self.model)
        self.assertEqual(memory.search(alice, "Windows", self.model), [])

    def test_request_lifecycle_and_conversation_isolation(self):
        alice = {"user_id": "alice", "tenant_id": "aurora"}
        anton = {"user_id": "anton", "tenant_id": "aurora"}
        conversation = conversations.create(alice)["id"]
        self.assertIsNone(conversations.history(anton, conversation))
        first = requests_store.begin(alice, conversation, "request-1", "Hello", "baseline-v1")
        self.assertEqual(first["state"], "running")
        with self.assertRaises(requests_store.RequestConflict):
            requests_store.begin(alice, conversation, "request-2", "Another", "baseline-v1")
        requests_store.finish(first["id"], "completed", "Hello back")
        repeated = requests_store.begin(alice, conversation, "request-1", "Hello", "baseline-v1")
        self.assertTrue(repeated["replayed"])
        self.assertEqual(repeated["response"], "Hello back")
        self.assertEqual([x["role"] for x in conversations.history(alice, conversation)], ["user", "assistant"])
        with self.assertRaises(requests_store.RequestConflict):
            requests_store.begin(alice, conversation, "request-1", "Changed", "baseline-v1")

    def test_proposal_confirmation_is_bound_and_repeated(self):
        alice = {"user_id": "alice", "tenant_id": "aurora"}
        anton = {"user_id": "anton", "tenant_id": "aurora"}
        conversation = conversations.create(alice)["id"]
        payload = {"service_id": "upload", "subject": "Problem", "description": "Cannot upload", "priority": "normal"}
        proposal = requests_store.propose(alice, conversation, payload)

        class FakeResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return {"ticket_id": "T-test"}

        class FakeClient:
            calls = 0

            def __init__(self, timeout):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def post(self, url, json, headers):
                FakeClient.calls += 1
                return FakeResponse()

        with patch("app.requests_store.httpx.Client", FakeClient):
            self.assertIsNone(requests_store.confirm(anton, proposal["proposal_id"], "Bearer test"))
            self.assertEqual(FakeClient.calls, 0)
            first = requests_store.confirm(alice, proposal["proposal_id"], "Bearer test")
            second = requests_store.confirm(alice, proposal["proposal_id"], "Bearer test")
        self.assertEqual(first, second)
        self.assertEqual(FakeClient.calls, 1)

    def test_changed_proposal_invalidates_old_confirmation(self):
        alice = {"user_id": "alice", "tenant_id": "aurora"}
        conversation = conversations.create(alice)["id"]
        payload = {"service_id": "upload", "subject": "Old", "description": "Old text", "priority": "normal"}
        old = requests_store.propose(alice, conversation, payload)
        requests_store.propose(alice, conversation, dict(payload, description="New text"))
        self.assertIsNone(requests_store.confirm(alice, old["proposal_id"], "Bearer test"))


if __name__ == "__main__":
    unittest.main()
