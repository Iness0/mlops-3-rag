import asyncio
import argparse
import json
import os
import threading
import time
import uuid

import httpx
import psycopg
import uvicorn

from app import agent
from app.evaluation import create_database, db_name, drop_database, port


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario", choices=("retry", "limit", "cancel"))
    args = parser.parse_args()
    database = db_name()
    create_database(database)
    previous_db = os.environ.get("PGDATABASE")
    os.environ["PGDATABASE"] = database
    requests_seen = []
    original_client = httpx.AsyncClient

    class DelayedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            chunk = {"choices": [{"delta": {"content": "Первый фрагмент."}}]}
            yield ("data: " + json.dumps(chunk) + "\n\n").encode()
            await asyncio.sleep(30)
            yield b"data: [DONE]\n\n"

    def handler(request):
        requests_seen.append(request.url.path)
        if args.scenario == "cancel":
            return httpx.Response(200, stream=DelayedStream(), headers={"Content-Type": "text/event-stream"})
        if args.scenario == "retry" and len(requests_seen) < 3:
            return httpx.Response(429, headers={"Retry-After": "0"})
        if args.scenario == "retry":
            delta = {"content": "Тестовый ответ после повторов."}
        else:
            delta = {"tool_calls": [{"index": 0, "id": "call-test", "type": "function",
                                     "function": {"name": "search_knowledge", "arguments": '{"query":"test"}'}}]}
        body = "data: " + json.dumps({"choices": [{"delta": delta}]}) + "\n\ndata: [DONE]\n\n"
        return httpx.Response(200, text=body, headers={"Content-Type": "text/event-stream"})

    def mocked_client(*args, **kwargs):
        return original_client(*args, transport=httpx.MockTransport(handler), **kwargs)

    agent.httpx.AsyncClient = mocked_client
    from app.main import app

    bind_port = port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=bind_port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{bind_port}"
        for _ in range(100):
            try:
                if httpx.get(base + "/health/live", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(.1)
        token = os.environ["TOKEN_ALICE"]
        headers = {"Authorization": "Bearer " + token}
        with httpx.Client(timeout=60) as client:
            response = client.post(base + "/conversations", headers=headers)
            response.raise_for_status()
            conversation_id = response.json()["id"]
            headers["Idempotency-Key"] = str(uuid.uuid4())
        events = []
        kind = None
        with httpx.Client(timeout=60) as client:
            with client.stream("POST", f"{base}/conversations/{conversation_id}/messages", headers=headers,
                               json={"content": "Тест управляемого сбоя."}) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if line.startswith("event: "):
                        kind = line[7:]
                    elif line.startswith("data: "):
                        events.append({"type": kind, "data": json.loads(line[6:])})
                        if args.scenario == "cancel" and kind == "text":
                            break
        state = None
        if args.scenario == "cancel":
            request_id = next(item["data"]["request_id"] for item in events if item["type"] == "status")
            for _ in range(50):
                with psycopg.connect(host=os.getenv("PGHOST", "postgres"), dbname=database,
                                     user=os.getenv("PGUSER", "nimbusdesk"), password=os.getenv("PGPASSWORD", "")) as db:
                    state = db.execute("SELECT state FROM requests WHERE id = %s", (request_id,)).fetchone()[0]
                if state != "running":
                    break
                time.sleep(.1)
            if state != "cancelled":
                raise RuntimeError(f"Expected cancelled state; got {state}")
        if args.scenario == "retry" and not any(item["type"] == "done" for item in events):
            raise RuntimeError("Retry scenario did not finish")
        if args.scenario == "limit" and not any(item["type"] == "error" for item in events):
            raise RuntimeError("Limit scenario did not stop")
        print(json.dumps({"scenario": args.scenario, "provider": "mock transport, no LLM call",
                          "simulated_provider_calls": len(requests_seen), "final_state": state, "events": events}, ensure_ascii=False))
    finally:
        server.should_exit = True
        thread.join(timeout=20)
        if previous_db is None:
            os.environ.pop("PGDATABASE", None)
        else:
            os.environ["PGDATABASE"] = previous_db
        drop_database(database)


if __name__ == "__main__":
    main()
