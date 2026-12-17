import argparse
import json
from pathlib import Path


def tags(span):
    return {item["key"]: item["value"] for item in span.get("tags", [])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("load_result", type=Path)
    parser.add_argument("trace_export", type=Path)
    args = parser.parse_args()
    load = json.loads(args.load_result.read_text(encoding="utf-8"))
    traces = json.loads(args.trace_export.read_text(encoding="utf-8"))["data"]
    by_request = {}
    for trace in traces:
        root = next((span for span in trace["spans"] if span["operationName"] == "agent.request"), None)
        if root is None:
            continue
        request_id = tags(root).get("request.id")
        if request_id:
            by_request[request_id] = [tags(span) for span in trace["spans"] if span["operationName"] == "llm.call"]
    records = []
    for request in load["requests"]:
        spans = by_request.get(request.get("request_id"))
        if spans is None:
            records.append({"request_id": request.get("request_id"), "status": "trace unavailable"})
            continue
        complete_cost = all("llm.cost.usd" in span for span in spans)
        complete_tokens = all("llm.usage.prompt_tokens" in span and "llm.usage.completion_tokens" in span for span in spans)
        records.append({"request_id": request["request_id"], "status": "complete" if complete_cost and complete_tokens else "partial",
                        "model_calls": len(spans),
                        "provider_requests": sum(1 + span["llm.retries"] for span in spans)
                            if all("llm.retries" in span for span in spans) else None,
                        "prompt_tokens": sum(span.get("llm.usage.prompt_tokens", 0) for span in spans) if complete_tokens else None,
                        "completion_tokens": sum(span.get("llm.usage.completion_tokens", 0) for span in spans) if complete_tokens else None,
                        "cost_usd": sum(span.get("llm.cost.usd", 0) for span in spans) if complete_cost else None})
    complete_costs = all(row.get("cost_usd") is not None for row in records)
    total_cost = sum(row["cost_usd"] for row in records) if complete_costs else None
    successful = load["summary"]["successes"]
    summary = {"requests": len(records), "complete_costs": complete_costs, "reported_total_usd": total_cost,
               "cost_per_success_usd": total_cost / successful if total_cost is not None and successful else None,
               "missing_or_partial": sum(row["status"] != "complete" for row in records)}
    target = args.load_result.with_name(args.load_result.stem + "-costs.json")
    target.write_text(json.dumps({"load_result": str(args.load_result), "trace_export": str(args.trace_export),
                                  "summary": summary, "requests": records}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(f"Saved to {target}")


if __name__ == "__main__":
    main()
