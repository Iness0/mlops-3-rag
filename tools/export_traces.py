import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


def main():
    url = "http://localhost:16686/api/traces?service=nimbusdesk-agent&limit=1000"
    with urllib.request.urlopen(url, timeout=15) as response:
        traces = json.load(response)
    directory = Path("reports/traces")
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = directory / f"jaeger-{stamp}.json"
    path.write_text(json.dumps(traces, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Exported {len(traces.get('data', []))} traces to {path}")


if __name__ == "__main__":
    main()
