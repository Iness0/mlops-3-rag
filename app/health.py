import argparse
import json
import os
import sys
import tomllib
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def read_json(url, headers=None):
    with urlopen(Request(url, headers=headers or {}), timeout=10) as response:
        return json.load(response)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip-llm', action='store_true', help='Check infrastructure without contacting a model')
    args = parser.parse_args(argv)
    failed = False
    from sqlalchemy import func, select
    from sqlalchemy.exc import SQLAlchemyError
    from app.database import connect
    try:
        with connect() as db:
            if db.execute(select(func.to_regtype('vector'))).scalar_one() is None:
                raise ValueError('vector extension is not installed')
        print('postgres/pgvector: available')
    except (SQLAlchemyError, ValueError) as exc:
        print(f'postgres/pgvector: unavailable ({type(exc).__name__})')
        failed = True
    for name, url in (
        ("agent", "http://127.0.0.1:8000/health/live"),
        ("domain", "http://domain:8001/health/live"),
        ("jaeger", "http://jaeger:16686/api/services"),
    ):
        try:
            read_json(url)
            print(f"{name}: available")
        except (OSError, ValueError, HTTPError, URLError) as exc:
            print(f"{name}: unavailable ({type(exc).__name__})")
            failed = True

    if args.skip_llm:
        print('LLM: skipped by request')
        return int(failed)

    key = os.getenv("OPENROUTER_API_KEY", "")
    config_path = Path(os.getenv("AGENT_CONFIG", "/app/config/baseline.toml"))
    config = tomllib.loads(config_path.read_text()) if config_path.exists() else {}
    model = os.getenv("OPENROUTER_MODEL") or config.get("model", "")
    if not key or not model:
        print("LLM: not checked (API key or model is not configured)")
    elif model != "openrouter/free" and not model.endswith(":free"):
        print("LLM: not checked (only free models are enabled)")
    else:
        try:
            payload = json.dumps({"model": model, "messages": [{"role": "user", "content": "Hi"}],
                                  "max_tokens": 1}).encode()
            request = Request("https://openrouter.ai/api/v1/chat/completions", data=payload,
                              headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
            with urlopen(request, timeout=30) as response:
                json.load(response)
            print(f"LLM: available ({model}; free one-token probe)")
        except (OSError, ValueError, HTTPError, URLError) as exc:
            print(f"LLM: unavailable ({type(exc).__name__})")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
