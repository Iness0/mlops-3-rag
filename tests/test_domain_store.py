import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from domain_service.store import IdempotencyConflict, Store

FIXTURE = Path(__file__).resolve().parents[1] / "data" / "service_state.json"
PAYLOAD = {"service_id": "upload", "subject": "Проблема", "description": "Не загружается файл", "priority": "normal"}


class DomainStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = str(Path(self.temp.name) / "state.db")
        self.store = Store(self.path)
        self.store.seed(FIXTURE)
        self.alice = self.store.identity("alice")
        self.anton = self.store.identity("anton")
        self.olga = self.store.identity("olga")
        self.boris = self.store.identity("boris")

    def test_isolation_and_region(self):
        ticket, _ = self.store.create_ticket(self.alice, "key", PAYLOAD)
        self.assertIsNone(self.store.ticket(self.anton, ticket["ticket_id"]))
        self.assertIsNone(self.store.ticket(self.boris, ticket["ticket_id"]))
        self.assertEqual(self.store.ticket(self.olga, ticket["ticket_id"]), ticket)
        self.assertEqual(self.store.account(self.alice)["plan"], "Team")
        self.assertEqual(self.store.status(self.alice, "upload")["status"], "degraded")
        self.assertEqual(self.store.status(self.boris, "upload")["status"], "operational")

    def test_retry_concurrent_and_reseed(self):
        def create(_):
            return self.store.create_ticket(self.alice, "request-1", PAYLOAD)
        with ThreadPoolExecutor(max_workers=4) as executor:
            results = list(executor.map(create, range(4)))
        self.assertEqual(sum(created for _, created in results), 1)
        ticket = results[0][0]
        self.assertTrue(all(result == ticket for result, _ in results))
        self.store.seed(FIXTURE)
        reopened = Store(self.path)
        self.assertEqual(reopened.ticket(self.alice, ticket["ticket_id"]), ticket)
        self.assertEqual(reopened.create_ticket(self.alice, "request-1", PAYLOAD), (ticket, False))
        with self.assertRaises(IdempotencyConflict):
            reopened.create_ticket(self.alice, "request-1", dict(PAYLOAD, subject="Другая проблема"))


if __name__ == "__main__":
    unittest.main()
