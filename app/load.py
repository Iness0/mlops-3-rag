import argparse
import hashlib
import json
import math
import os
import statistics
import tempfile
import time
import tomllib
import uuid
import httpx

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from app.evaluation import create_database, db_name, drop_database, port, start_server, stop, source_hash
from app.knowledge import INDEX_VERSION, MODEL, embedder, seed
from app.settings import asset_hashes


def percentile(values, percentile_value):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * percentile_value) - 1)] if ordered else None


def run_request(base, user, token, conversation_id, text, label):
    started = time.monotonic()
    result = {"case_id": label, "user_id": user, "ttft_ms": None, "success": False}
    headers = {"Authorization": "Bearer " + token, "Idempotency-Key": str(uuid.uuid4())}
    try:
        with httpx.Client(timeout=130) as client:
            with client.stream("POST", f"{base}/conversations/{conversation_id}/messages",
                               headers=headers, json={"content": text}) as response:
                result["http_status"] = response.status_code
                response.raise_for_status()
                kind = None
                for line in response.iter_lines():
                    if line.startswith("event: "):
                        kind = line[7:]
                    elif line.startswith("data: "):
                        data = json.loads(line[6:])
                        if kind == "status":
                            result["request_id"] = data.get("request_id")
                        elif kind == "text" and data.get("text") and result["ttft_ms"] is None:
                            result["ttft_ms"] = round((time.monotonic() - started) * 1000, 2)
                        elif kind == "done":
                            result["success"] = True
                        elif kind == "error":
                            result["error"] = data.get("message", "unknown")
    except Exception as exc:
        result["error"] = type(exc).__name__
    result["duration_ms"] = round((time.monotonic() - started) * 1000, 2)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=("baseline", "candidate"), default="baseline")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--requests", type=int, default=30)
    args = parser.parse_args()
    if args.concurrency < 1 or args.requests < 1:
        parser.error("Concurrency and request count must be positive")
    cases = [json.loads(line) for line in Path("/app/data/cases_eval.jsonl").read_text(encoding="utf-8").splitlines()]
    cases = [case for case in cases if case["case_id"] in ("eval-01", "eval-02", "eval-07", "eval-09")]
    database = db_name()
    created = False
    previous_db = os.environ.get("PGDATABASE")
    domain = app = None
    try:
        create_database(database)
        created = True
        os.environ["PGDATABASE"] = database
        seed("/app/data/knowledge.jsonl", embedder())
        with tempfile.TemporaryDirectory(prefix="nimbus-load-") as temp:
            domain_port, app_port = port(), port()
            while app_port == domain_port:
                app_port = port()
            env = dict(os.environ, DOMAIN_DB_PATH=f"{temp}/state.sqlite3",
                       DOMAIN_BASE_URL=f"http://127.0.0.1:{domain_port}",
                       AGENT_CONFIG=f"/app/config/{args.config}.toml")
            domain = start_server("domain_service.main:app", domain_port, env)
            app = start_server("app.main:app", app_port, env)
            base = f"http://127.0.0.1:{app_port}"
            jobs = []
            with httpx.Client(timeout=10) as client:
                for i in range(args.requests + 1):
                    case = cases[i % len(cases)]
                    step = case["steps"][0]
                    user = step["user_id"]
                    token = env.get("TOKEN_" + user.upper(), "")
                    if not token:
                        raise RuntimeError(f"Token not configured for {user}")
                    response = client.post(base + "/conversations", headers={"Authorization": "Bearer " + token})
                    response.raise_for_status()
                    jobs.append((base, user, token, response.json()["id"], step["text"], case["case_id"]))
            warmup = run_request(*jobs.pop(0))
            print(f"Warmup: {'success' if warmup['success'] else 'failed'}", flush=True)
            started = time.monotonic()
            with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
                results = list(executor.map(lambda job: run_request(*job), jobs))
            elapsed = time.monotonic() - started
            ttft = [item["ttft_ms"] for item in results if item["ttft_ms"] is not None]
            durations = [item["duration_ms"] for item in results]
            summary = {"concurrency": args.concurrency, "requests": len(results),
                       "successes": sum(item["success"] for item in results),
                       "errors": sum(not item["success"] for item in results),
                       "ttft_p50_ms": statistics.median(ttft) if ttft else None,
                       "ttft_p95_ms": percentile(ttft, .95),
                       "duration_p50_ms": statistics.median(durations),
                       "duration_p95_ms": percentile(durations, .95),
                       "elapsed_seconds": round(elapsed, 3), "requests_per_second": len(results) / elapsed,
                       "ttft_sample_size": len(ttft), "p95_note": "Small sample; p95 is uncertain."}
            output = Path("/reports/results")
            output.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            target = output / f"load-{args.config}-c{args.concurrency}-{stamp}-{uuid.uuid4().hex[:8]}.json"
            target.write_text(json.dumps({**asset_hashes(tomllib.loads(Path(f"/app/config/{args.config}.toml").read_text())), "config": args.config, "embedding_model": MODEL,
                                          "app_sha256": source_hash(Path("/app")),
                                          "config_sha256": hashlib.sha256(Path(f"/app/config/{args.config}.toml").read_bytes()).hexdigest(),
                                          "model_override": os.getenv("OPENROUTER_MODEL") or None,
                                          "index_version": INDEX_VERSION, "warmup": warmup,
                                          "mixture": [case["case_id"] for case in cases],
                                          "summary": summary, "requests": results}, ensure_ascii=False, indent=2),
                              encoding="utf-8")
            print(json.dumps(summary, ensure_ascii=False), flush=True)
            print(f"Results saved to {target}", flush=True)
    finally:
        stop(app)
        stop(domain)
        if previous_db is None:
            os.environ.pop("PGDATABASE", None)
        else:
            os.environ["PGDATABASE"] = previous_db
        if created:
            drop_database(database)


if __name__ == "__main__":
    main()
