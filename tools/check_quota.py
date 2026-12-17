import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    key = os.getenv('OPENROUTER_API_KEY', '')
    if not key and Path('.env').exists():
        for line in Path('.env').read_text().splitlines():
            if line.strip().startswith('OPENROUTER_API_KEY='):
                key = line.split('=', 1)[1].strip().strip('"\x27')
    if not key:
        raise SystemExit('OPENROUTER_API_KEY is not configured')
    with urlopen(Request('https://openrouter.ai/api/v1/key',
                        headers={'Authorization': 'Bearer ' + key}), timeout=20) as response:
        data = json.load(response)['data']
        result = {'checked_at_utc': datetime.now(timezone.utc).isoformat(), 'http_status': response.status,
                  **{field: data[field] for field in ('free_model_daily_requests', 'usage_daily') if field in data}}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
