import asyncio
import unittest
from unittest.mock import patch

import httpx

from app.agent import execute_tool, open_model_stream


class AgentToolTests(unittest.TestCase):
    def run_tool(self, name, arguments):
        return asyncio.run(execute_tool(name, arguments, {"user_id": "alice", "tenant_id": "aurora", "role": "user"},
                                        "Bearer test", "conversation", None, {"search_top_k": 5}))

    def test_unknown_tool_and_extra_identity_are_rejected(self):
        self.assertIn("error", self.run_tool("shell", '{"command": "id"}'))
        self.assertIn("error", self.run_tool("get_account", '{"tenant_id": "borealis"}'))
        self.assertIn("error", self.run_tool("get_service_status", '{"service_id": "../../other"}'))

    def test_malformed_arguments_are_controlled(self):
        self.assertIn("error", self.run_tool("search_knowledge", "not-json"))
        self.assertIn("error", self.run_tool("get_ticket", '{}'))

    def test_model_retries_rate_limit_without_paid_calls(self):
        attempts = []

        def handler(request):
            attempts.append(request)
            if len(attempts) < 3:
                return httpx.Response(429, headers={"Retry-After": "0"})
            return httpx.Response(200, text="ok")

        async def run():
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                response, retries = await open_model_stream(client, {}, "test-key")
                await response.aclose()
                self.assertEqual((response.status_code, retries), (200, 2))

        asyncio.run(run())
        self.assertEqual(len(attempts), 3)

    def test_model_timeout_has_bounded_retries(self):
        calls = []

        def handler(request):
            calls.append(1)
            raise httpx.ConnectTimeout("simulated")

        async def run():
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                with patch("app.agent.asyncio.sleep", return_value=None):
                    with self.assertRaises(RuntimeError):
                        await open_model_stream(client, {}, "test-key")

        asyncio.run(run())
        self.assertEqual(len(calls), 3)


if __name__ == "__main__":
    unittest.main()
