import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
import uuid


def main():
    parser = argparse.ArgumentParser(description="NimbusDesk CLI")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--token-env", default="TOKEN_ALICE")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("new")
    chat = commands.add_parser("chat")
    chat.add_argument("conversation_id")
    chat.add_argument("text")
    chat.add_argument("--idempotency-key", default=None)
    chat.add_argument("--service", choices=("upload", "auth", "search"), default=None)
    confirm = commands.add_parser("confirm")
    confirm.add_argument("proposal_id")
    remember = commands.add_parser("remember")
    remember.add_argument("text")
    find = commands.add_parser("memories")
    find.add_argument("query")
    update = commands.add_parser("update-memory")
    update.add_argument("memory_id")
    update.add_argument("text")
    delete = commands.add_parser("delete-memory")
    delete.add_argument("memory_id")
    args = parser.parse_args()
    token = os.environ.get(args.token_env, "")
    if not token:
        parser.error(f"Environment variable {args.token_env} is not set")
    headers = {"Authorization": "Bearer " + token}
    body = None
    method = "GET"
    if args.command == "new":
        method, path = "POST", "/conversations"
    elif args.command == "chat":
        method, path = "POST", f"/conversations/{args.conversation_id}/messages"
        headers["Idempotency-Key"] = args.idempotency_key or str(uuid.uuid4())
        body = {"content": args.text}
        if args.service is not None:
            body["service_id"] = args.service
    elif args.command == "confirm":
        method, path = "POST", f"/proposals/{args.proposal_id}/confirm"
    elif args.command == "remember":
        method, path, body = "POST", "/memories", {"content": args.text}
    elif args.command == "memories":
        path = "/memories?" + urllib.parse.urlencode({"query": args.query})
    elif args.command == "update-memory":
        method, path, body = "PUT", f"/memories/{args.memory_id}", {"content": args.text}
    else:
        method, path = "DELETE", f"/memories/{args.memory_id}"
    if body is not None:
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(args.url.rstrip("/") + path, method=method, headers=headers,
                                     data=json.dumps(body).encode() if body is not None else None)
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            if args.command != "chat":
                print(response.read().decode() or "OK")
                return
            kind = ""
            failed = False
            for raw in response:
                line = raw.decode().strip()
                if line.startswith("event: "):
                    kind = line[7:]
                elif line.startswith("data: "):
                    item = json.loads(line[6:])
                    if kind == "text":
                        print(item["text"], end="", flush=True)
                    elif kind == "tool" and item.get("name") == "prepare_ticket":
                        print("\nProposal:", json.dumps(item["result"], ensure_ascii=False))
                    elif kind == "error":
                        print("\nError:", item.get("message"), file=sys.stderr)
                        failed = True
            print()
            if failed:
                raise SystemExit(1)
    except urllib.error.HTTPError as exc:
        print(f"HTTP {exc.code}: {exc.read().decode()}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
