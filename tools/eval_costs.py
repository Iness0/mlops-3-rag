import argparse
import json
from pathlib import Path


def tags(span):
    return {item["key"]: item["value"] for item in span.get("tags", [])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("trace_export", type=Path)
    args = parser.parse_args()
    attempts = [item for line in args.evaluation.read_text(encoding="utf-8").splitlines()
                if line.strip() for item in [json.loads(line)] if item.get("type") == "attempt"]
    traces = json.loads(args.trace_export.read_text(encoding="utf-8"))["data"]
    by_request = {}
    for trace in traces:
        root = next((span for span in trace["spans"] if span["operationName"] == "agent.request"), None)
        if root and (request_id := tags(root).get("request.id")):
            by_request[request_id] = [tags(span) for span in trace["spans"] if span["operationName"] == "llm.call"]
    rows = []
    for attempt in attempts:
        for step in (item for item in attempt["steps"] if item["operation"] == "message"):
            status = next((event for event in step.get("events", []) if event["type"] == "status"), None)
            request_id = status["data"].get("request_id") if status else None
            spans = by_request.get(request_id)
            row = {"case_id": attempt["case_id"], "repeat": attempt["repeat"], "request_id": request_id}
            if spans is None:
                row["status"] = "trace unavailable"
            else:
                cost_known = all("llm.cost.usd" in span for span in spans)
                tokens_known = all("llm.usage.prompt_tokens" in span and "llm.usage.completion_tokens" in span for span in spans)
                row.update({"status": "complete" if cost_known and tokens_known else "partial", "model_calls": len(spans),
                            "provider_requests": sum(1 + s["llm.retries"] for s in spans)
                                if all("llm.retries" in s for s in spans) else None,
                            "prompt_tokens": sum(s["llm.usage.prompt_tokens"] for s in spans) if tokens_known else None,
                            "completion_tokens": sum(s["llm.usage.completion_tokens"] for s in spans) if tokens_known else None,
                            "cost_usd": sum(s["llm.cost.usd"] for s in spans) if cost_known else None})
            rows.append(row)
    known_cost = all(row.get("cost_usd") is not None for row in rows) and bool(rows)
    summary = {"messages": len(rows), "complete": sum(row.get("status") == "complete" for row in rows),
               "unavailable_or_partial": sum(row.get("status") != "complete" for row in rows),
               "total_cost_usd": sum(row["cost_usd"] for row in rows) if known_cost else None}
    target = args.evaluation.with_name(args.evaluation.stem + "-costs.json")
    target.write_text(json.dumps({"evaluation": str(args.evaluation), "trace_export": str(args.trace_export),
                                  "summary": summary, "requests": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(f"Saved to {target}")


if __name__ == "__main__":
    main()
