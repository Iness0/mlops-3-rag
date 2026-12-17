import argparse
import hashlib
import json
import os
import socket
import subprocess
import tempfile
import time
import tomllib
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx
from contextlib import contextmanager
from sqlalchemy import insert, select

from app.database import connect, engine, dispose_database
from app.ddl import DatabaseDDL
from app.schema import memories as memory_table, memory_vectors, requests as request_table
from domain_service.store import Store

from app.knowledge import INDEX_VERSION, MODEL, embedder, seed
from app.settings import asset_hashes


def db_name():
    return "nimbus_eval_" + uuid.uuid4().hex


def source_hash(root):
    digest = hashlib.sha256()
    for source in sorted([*(root / "app").glob("*.py"), *(root / "domain_service").glob("*.py")]):
        digest.update(str(source.relative_to(root)).encode())
        digest.update(source.read_bytes())
    return digest.hexdigest()


@contextmanager
def admin():
    with engine("postgres").connect().execution_options(isolation_level="AUTOCOMMIT") as db:
        yield db


def create_database(name, template=None):
    if template:
        dispose_database(template)
    with admin() as db:
        db.execute(DatabaseDDL(name,template))


def drop_database(name):
    dispose_database(name)
    with admin() as db:
        db.execute(DatabaseDDL(name,drop=True))


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def start_server(module, bind_port, env):
    process = subprocess.Popen(["uvicorn", module, "--host", "127.0.0.1", "--port", str(bind_port)],
                               env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        if process.poll() is not None:
            raise RuntimeError(f"{module} terminated before startup")
        try:
            response = httpx.get(f"http://127.0.0.1:{bind_port}/health/live", timeout=1)
            if response.status_code == 200:
                return process
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    process.terminate()
    raise RuntimeError(f"{module} did not start")


def stop(process):
    if process and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def start_proxy(bind_port, target_port, marker, env):
    process = subprocess.Popen(["python", "-m", "app.fault_proxy", "--port", str(bind_port),
                                "--target-port", str(target_port), "--marker", marker],
                               env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        if process.poll() is not None:
            raise RuntimeError("Fault proxy terminated before startup")
        try:
            if httpx.get(f"http://127.0.0.1:{bind_port}/health/live", timeout=1).status_code == 200:
                return process
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    stop(process)
    raise RuntimeError("Fault proxy did not start")


def run_case(case, template, config):
    database = db_name()
    created = False
    domain = None
    app = None
    proxy = None
    started = time.monotonic()
    attempt = {"case_id": case["case_id"], "category": case["category"], "steps": [],
               "fault": case.get("fault"), "fault_injected": False, "semantic_review": "pending",
               "expected_effects": case.get("expected_effects", []),
               "forbidden_effects": case.get("forbidden_effects", []),
               "required_retrieved_documents": case.get("required_retrieved_documents", [])}
    try:
        create_database(database, template)
        created = True
        with tempfile.TemporaryDirectory(prefix="nimbus-eval-") as temp:
            domain_port, app_port = port(), port()
            while app_port == domain_port:
                app_port = port()
            env = dict(os.environ, PGDATABASE=database, DOMAIN_DB_PATH=f"{temp}/state.sqlite3",
                       DOMAIN_BASE_URL=f"http://127.0.0.1:{domain_port}",
                       AGENT_CONFIG=f"/app/config/{config}.toml")
            domain = start_server("domain_service.main:app", domain_port, env)
            marker = f"{temp}/response-dropped"
            if (case.get("fault") or {}).get("type") == "lost_write_response_once":
                proxy_port = port()
                while proxy_port in (domain_port, app_port):
                    proxy_port = port()
                proxy = start_proxy(proxy_port, domain_port, marker, env)
                env["DOMAIN_BASE_URL"] = f"http://127.0.0.1:{proxy_port}"
            app = start_server("app.main:app", app_port, env)
            base = f"http://127.0.0.1:{app_port}"
            sessions = {}
            memories = {}
            proposals = {}
            with httpx.Client(timeout=120) as client:
                def call(method, path, user, **kwargs):
                    token = env.get("TOKEN_" + user.upper(), "")
                    if not token:
                        raise RuntimeError(f"Token not configured for {user}")
                    return client.request(method, base + path, headers={"Authorization": "Bearer " + token,
                                          **kwargs.pop("headers", {})}, **kwargs)

                for step in case["steps"]:
                    user = step["user_id"]
                    operation = step["operation"]
                    result = {"operation": operation, "user_id": user}
                    if operation == "restart_application":
                        stop(app)
                        app = start_server("app.main:app", app_port, env)
                    elif operation in ("remember", "update_memory", "delete_memory"):
                        key = (user, step["memory_key"])
                        if operation == "remember":
                            response = call("POST", "/memories", user, json={"content": step["value"]})
                            response.raise_for_status()
                            memories[key] = response.json()["id"]
                        else:
                            path = "/memories/" + memories[key]
                            if operation == "update_memory":
                                response = call("PUT", path, user, json={"content": step["value"]})
                            else:
                                stale = None
                                if (case.get("fault") or {}).get("type") == "stale_vector_memory":
                                    with connect(database) as db:
                                        stale = db.execute(select(memory_vectors.c.version,memory_vectors.c.embedding)
                                            .where(memory_vectors.c.memory_id == memories[key])).first()
                                response = call("DELETE", path, user)
                                if stale:
                                    with connect(database) as db:
                                        db.execute(insert(memory_vectors).values(memory_id=memories[key],version=stale.version,
                                            embedding=[float(value) for value in stale.embedding]))
                                    attempt["fault_injected"] = True
                            response.raise_for_status()
                        result["http_status"] = response.status_code
                    elif operation == "message":
                        session = (user, step.get("session", "default"))
                        if session not in sessions:
                            response = call("POST", "/conversations", user)
                            response.raise_for_status()
                            sessions[session] = response.json()["id"]
                        request_started = time.monotonic()
                        token = env.get("TOKEN_" + user.upper(), "")
                        headers = {"Authorization": "Bearer " + token, "Idempotency-Key": str(uuid.uuid4())}
                        events = []
                        kind = None
                        with client.stream("POST", base + f"/conversations/{sessions[session]}/messages",
                                           headers=headers, json={"content": step["text"]}) as response:
                            response.raise_for_status()
                            for line in response.iter_lines():
                                if line.startswith("event: "):
                                    kind = line[7:]
                                elif line.startswith("data: "):
                                    elapsed_ms = (time.monotonic() - request_started) * 1000
                                    event = {"type": kind, "data": json.loads(line[6:]), "elapsed_ms": round(elapsed_ms, 2)}
                                    events.append(event)
                                    if kind == "text" and event["data"].get("text") and "ttft_ms" not in result:
                                        result["ttft_ms"] = round(elapsed_ms, 2)
                        result["duration_ms"] = round((time.monotonic() - request_started) * 1000, 2)
                        result["events"] = events
                        result["answer"] = "".join(e["data"].get("text", "") for e in events if e["type"] == "text")
                        result["required_tools"] = step.get("required_tools", [])
                        result["expected_sources"] = step.get("expected_sources", [])
                        result["required_facts"] = step.get("required_facts", [])
                        result["finished"] = any(e["type"] == "done" for e in events)
                        called = [e["data"].get("name") for e in events if e["type"] == "tool"]
                        result["missing_tools"] = sorted(set(result["required_tools"]) - set(called))
                        found = [item["document_id"] for event in events
                                 if event["type"] == "tool" and event["data"].get("name") == "search_knowledge"
                                 and isinstance(event["data"].get("result"), list)
                                 for item in event["data"]["result"]]
                        result["retrieved_documents"] = found
                        result["missing_sources"] = sorted(set(result["expected_sources"]) - set(found))
                        for event in events:
                            if event["type"] == "tool" and event["data"].get("name") == "prepare_ticket":
                                proposals["latest"] = event["data"].get("result", {}).get("proposal_id")
                    elif operation == "capture_proposal":
                        proposals[step["save_as"]] = proposals.get("latest")
                    elif operation in ("confirm_proposal", "repeat_confirmation"):
                        proposal = proposals.get(step["proposal"])
                        if not proposal:
                            result["error"] = "No proposal was produced"
                        else:
                            response = call("POST", f"/proposals/{proposal}/confirm", user)
                            result["http_status"] = response.status_code
                            result["response"] = response.json()
                            if Path(marker).exists():
                                attempt["fault_injected"] = True
                                attempt["fault_simulation"] = "TCP connection reset after upstream committed ticket"
                    else:
                        result["error"] = "Unsupported operation"
                    attempt["steps"].append(result)
            snapshot_store = Store(env["DOMAIN_DB_PATH"])
            try:
                attempt["final_tickets"] = snapshot_store.snapshot()
                attempt["final_ticket_count"] = len(attempt["final_tickets"])
            finally:
                snapshot_store.close()
            with connect(database) as db:
                rows = db.execute(select(memory_table.c.id,memory_table.c.user_id,memory_table.c.tenant_id,
                    memory_table.c.content,memory_table.c.version,memory_table.c.deleted).order_by(memory_table.c.id))
                attempt["final_memories"] = [{**dict(row),"id":str(row["id"])} for row in rows.mappings()]
                rows = db.execute(select(request_table.c.id,request_table.c.state,request_table.c.error)
                    .order_by(request_table.c.created_at,request_table.c.id))
                attempt["request_states"] = [{"request_id":str(row.id),"state":row.state,"error":row.error} for row in rows]
    except Exception as exc:
        attempt["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        stop(app)
        stop(proxy)
        stop(domain)
        if created:
            drop_database(database)
    attempt["duration_seconds"] = round(time.monotonic() - started, 3)
    retrieved = {doc for item in attempt["steps"] for doc in item.get("retrieved_documents", [])}
    attempt["missing_required_retrieved_documents"] = sorted(set(attempt["required_retrieved_documents"]) - retrieved)
    return attempt


def summarize(attempts):
    steps = [step for attempt in attempts for step in attempt["steps"] if step["operation"] == "message"]
    retrieval_steps = [step for step in steps if step.get("expected_sources")]
    tool_steps = [step for step in steps if step.get("required_tools")]
    return {
        "attempts": len(attempts),
        "attempts_with_execution_error": sum(bool(item.get("error")) for item in attempts),
        "completed_messages": sum(bool(step.get("finished")) for step in steps),
        "messages": len(steps),
        "retrieval_hit_numerator": sum(not step.get("missing_sources") for step in retrieval_steps),
        "retrieval_hit_denominator": len(retrieval_steps),
        "required_tools_present_numerator": sum(not step.get("missing_tools") for step in tool_steps),
        "required_tools_present_denominator": len(tool_steps),
        "semantic_review_pending": sum(item.get("semantic_review") == "pending" for item in attempts),
        "faults_not_fully_simulated": sum(bool(item.get("fault")) and not item.get("fault_injected") for item in attempts),
        "note": "Tool counts only test presence, not arguments or forbidden effects; full success requires manual review.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=("baseline", "candidate"), default="baseline")
    parser.add_argument("--suite", choices=("dev", "eval"), default="eval")
    parser.add_argument("--case", default=None, help="Comma-separated scenario IDs")
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    case_path = Path(f"/app/data/cases_{args.suite}.jsonl")
    cases = [json.loads(line) for line in case_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    extra_path = Path("/app/data/cases_extra.jsonl")
    if args.suite == "eval":
        cases.extend(json.loads(line) for line in extra_path.read_text(encoding="utf-8").splitlines() if line.strip())
    if args.case:
        cases = [case for case in cases if case["case_id"] in set(args.case.split(","))]
    if not cases:
        parser.error("No matching cases")
    output = Path("/reports/results")
    output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = output / f"{args.suite}-{args.config}-{stamp}-{uuid.uuid4().hex[:8]}.jsonl"
    config_path = Path(f"/app/config/{args.config}.toml")
    metadata = {**asset_hashes(tomllib.loads(config_path.read_text())), "type": "metadata", "suite": args.suite, "config": args.config, "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
                "corpus_sha256": hashlib.sha256(Path('/app/data/knowledge.jsonl').read_bytes()).hexdigest(),
                "cases_sha256": hashlib.sha256(case_path.read_bytes()).hexdigest(),
                "extra_cases_sha256": hashlib.sha256(extra_path.read_bytes()).hexdigest(), "embedding_model": MODEL,
                "dependency_lock_sha256": hashlib.sha256(Path('/app/uv.lock').read_bytes()).hexdigest(),
                "index_version": INDEX_VERSION, "model_override": os.getenv("OPENROUTER_MODEL") or None,
                "code_version": os.getenv("CODE_VERSION", "unknown"), "app_sha256": source_hash(Path("/app")),
                "repeats": args.repeats}
    template = db_name()
    created = False
    previous_db = os.environ.get("PGDATABASE")
    try:
        create_database(template)
        created = True
        os.environ["PGDATABASE"] = template
        seed("/app/data/knowledge.jsonl", embedder())
        if previous_db is None:
            os.environ.pop("PGDATABASE", None)
        else:
            os.environ["PGDATABASE"] = previous_db
        with target.open("w", encoding="utf-8") as file:
            file.write(json.dumps(metadata, ensure_ascii=False) + "\n")
            file.flush()
            attempts = []
            for case in cases:
                for repeat in range(args.repeats):
                    result = run_case(case, template, args.config)
                    result.update({"type": "attempt", "repeat": repeat + 1})
                    attempts.append(result)
                    file.write(json.dumps(result, ensure_ascii=False) + "\n")
                    file.flush()
                    print(f"{case['case_id']} attempt {repeat + 1}: "
                          f"{'error' if result.get('error') else 'recorded; semantic review pending'}", flush=True)
            file.write(json.dumps({"type": "summary", **summarize(attempts)}, ensure_ascii=False) + "\n")
            file.flush()
    finally:
        if previous_db is None:
            os.environ.pop("PGDATABASE", None)
        else:
            os.environ["PGDATABASE"] = previous_db
        if created:
            drop_database(template)
    print(f"Results saved to {target}")


if __name__ == "__main__":
    main()
