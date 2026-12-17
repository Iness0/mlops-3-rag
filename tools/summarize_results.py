import argparse
import json
from pathlib import Path


def summarize(path):
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    attempts = [row for row in records if row.get("type") == "attempt"]
    steps = [step for row in attempts for step in row.get("steps", []) if step["operation"] == "message"]
    retrieval = [step for step in steps if step.get("expected_sources")]
    tools = [step for step in steps if step.get("required_tools")]
    def first_search_documents(step):
        event = next((event for event in step.get("events", []) if event["type"] == "tool" and
                      event["data"].get("name") == "search_knowledge"), None)
        result = event["data"].get("result") if event else None
        return {row["document_id"] for row in result[:5]} if isinstance(result, list) else set()
    return {"file": str(path), "metadata": next(row for row in records if row.get("type") == "metadata"),
            "attempts": len(attempts), "messages": len(steps),
            "completed_messages": sum(step.get("finished") is True for step in steps),
            "retrieval_all_required_hit": sum(not step.get("missing_sources") for step in retrieval),
            "retrieval_denominator": len(retrieval),
            "retrieval_first_query_all_required_hit": sum(set(step["expected_sources"]) <= first_search_documents(step)
                                                          for step in retrieval),
            "retrieval_document_hits_first_query": sum(len(set(step["expected_sources"]) & first_search_documents(step))
                                                       for step in retrieval),
            "retrieval_document_denominator": sum(len(set(step["expected_sources"])) for step in retrieval),
            "required_tools_present": sum(not step.get("missing_tools") for step in tools),
            "required_tools_denominator": len(tools),
            "uncompleted_messages": [{"case_id": row["case_id"], "repeat": row["repeat"],
                "errors": [e["data"] for e in step.get("events", []) if e["type"] == "error"]}
                for row in attempts for step in row.get("steps", [])
                if step["operation"] == "message" and not step.get("finished")],
            "full_scenario_success": None,
            "note": "Semantic review and database-effect validation are required for full scenario success."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps([summarize(path) for path in args.results], ensure_ascii=False, indent=2))
