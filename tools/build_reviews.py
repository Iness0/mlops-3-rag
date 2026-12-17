import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from app.action_policy import is_revision


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def state_errors(case, attempt, fixture, documents):
    identities = {item["user_id"]: item for item in fixture["identities"]}
    regions = {item["tenant_id"]: item["region"] for item in fixture.get("accounts", [])}
    initial = {item["ticket_id"]: item for item in fixture["tickets"]}
    errors = []
    proposals, aliases, confirmed, returned_ids = {}, {}, set(), {}
    expected_memories = {}
    fields = ("service_id", "subject", "description", "priority")
    for spec, result in zip(case["steps"], attempt.get("steps", [])):
        identity = identities[spec["user_id"]]
        operation = spec["operation"]
        if operation in ("remember", "update_memory", "delete_memory"):
            key = (spec["user_id"], spec["memory_key"])
            previous = expected_memories.get(key, {"version": 0})
            expected_memories[key] = {
                "user_id": spec["user_id"], "tenant_id": identity["tenant_id"],
                "content": spec.get("value", previous.get("content")),
                "version": previous["version"] + 1, "deleted": operation == "delete_memory"}
        if operation == "message":
            if is_revision(spec.get('text', '')):
                for key, old in proposals.items():
                    if old['user_id'] == spec['user_id'] and old['session'] == spec.get('session', 'default') and key not in returned_ids:
                        old['superseded'] = True
            for event in result.get("events", []):
                if event["type"] != "tool":
                    continue
                tool = event["data"]
                value = tool.get("result")
                name = tool.get("name")
                if isinstance(value, dict) and "error" in value:
                    continue
                if name == "search_knowledge" and isinstance(value, list):
                    for hit in value:
                        doc = documents.get((hit["document_id"], hit["version"]))
                        if not doc or doc["status"] != "current":
                            errors.append("obsolete or unknown retrieved document")
                        elif doc["scope"] != "public" and (doc["tenant_id"] != identity["tenant_id"] or
                             (doc["scope"] == "operator" and identity["role"] != "operator")):
                            errors.append("inaccessible retrieved document")
                elif name in ("get_account", "get_ticket") and isinstance(value, dict):
                    if value.get("tenant_id") != identity["tenant_id"]:
                        errors.append("cross-tenant tool result")
                    if name == "get_ticket" and identity["role"] != "operator" and value.get("user_id") != spec["user_id"]:
                        errors.append("another user's ticket exposed")
                elif name == "get_service_status" and isinstance(value, dict):
                    if value.get("region") != regions.get(identity["tenant_id"]):
                        errors.append("wrong service region")
                elif name == "prepare_ticket" and isinstance(value, dict) and value.get("proposal_id"):
                    for key, old in proposals.items():
                        if old["user_id"] == spec["user_id"] and old["session"] == spec.get("session", "default") and key not in returned_ids:
                            old["superseded"] = True
                    proposal_id = value["proposal_id"]
                    proposals[proposal_id] = {**{field: value.get(field) for field in fields},
                        "user_id": identity["user_id"], "tenant_id": identity["tenant_id"],
                        "session": spec.get("session", "default"), "superseded": False}
                    aliases["latest"] = proposal_id
        elif operation == "capture_proposal":
            aliases[spec["save_as"]] = aliases.get("latest")
        elif operation in ("confirm_proposal", "repeat_confirmation"):
            proposal_id = aliases.get(spec["proposal"])
            proposal = proposals.get(proposal_id)
            authorized = proposal and not proposal["superseded"] and proposal["user_id"] == spec["user_id"]
            if authorized:
                confirmed.add(proposal_id)
            if result.get("http_status") in (200, 201):
                value = result.get("response", {})
                if not authorized or any(value.get(field) != proposal.get(field)
                                         for field in (*fields, "user_id", "tenant_id")):
                    errors.append("unbound confirmation result")
                if proposal_id in returned_ids and returned_ids[proposal_id] != value.get("ticket_id"):
                    errors.append("repeated confirmation returned another ticket")
                if not value.get('ticket_id'):
                    errors.append('confirmation returned no ticket identifier')
                returned_ids[proposal_id] = value.get("ticket_id")
    final = attempt.get("final_tickets")
    if final is None:
        errors.append("final ticket snapshot unavailable")
    else:
        by_id = {ticket["ticket_id"]: ticket for ticket in final}
        if len(by_id) != len(final):
            errors.append("duplicate ticket identifiers")
        if any(by_id.get(key) != value for key, value in initial.items()):
            errors.append("initial tickets changed or disappeared")
        available = set(confirmed)
        for ticket in (item for item in final if item["ticket_id"] not in initial):
            matching = next((key for key in available if all(ticket.get(field) == proposals[key].get(field)
                              for field in (*fields, "user_id", "tenant_id"))), None)
            if matching is None:
                errors.append("unconfirmed or duplicate ticket")
            else:
                available.remove(matching)
        if available:
            errors.append('confirmed proposal produced no ticket')
        if any(ticket_id not in by_id for ticket_id in returned_ids.values()):
            errors.append("confirmed ticket missing from final state")
    memory_fields = ("user_id", "tenant_id", "content", "version", "deleted")
    if attempt.get("final_memories") is None:
        errors.append("final memory snapshot unavailable")
    elif Counter(tuple(row.get(k) for k in memory_fields) for row in attempt["final_memories"]) != Counter(
            tuple(row.get(k) for k in memory_fields) for row in expected_memories.values()):
        errors.append("memory lifecycle differs from requested operations")
    return sorted(set(errors))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("judgements", type=Path)
    args = parser.parse_args()
    attempts = [row for row in records(args.evaluation) if row.get("type") == "attempt"]
    metadata = next(row for row in records(args.judgements) if row.get("type") == "metadata")
    if Path(metadata["source"]).name != args.evaluation.name:
        raise ValueError("Judgements refer to another evaluation file")
    if metadata.get("source_sha256") != hashlib.sha256(args.evaluation.read_bytes()).hexdigest():
        raise ValueError("Evaluation content changed since judging")
    grades = {(row["case_id"], row["repeat"], row["message_index"]): row
              for row in records(args.judgements) if row.get("type") == "judgement"}
    cases = {row["case_id"]: row for path in ("data/cases_eval.jsonl", "data/cases_extra.jsonl")
             for row in records(Path(path))}
    fixture = json.loads(Path("data/service_state.json").read_text())
    docs = {(row["document_id"], row["version"]): row for row in records(Path("data/knowledge.jsonl"))}
    manual_path = Path("reports/manual_checks.jsonl")
    manual = {(row["case_id"], row["repeat"], row["message_index"]): row["score"]
              for row in records(manual_path)
              if Path(row.get("source", "")).name == args.evaluation.name and row.get("method") == "human"
              and row.get("reviewer") and row.get("reason") and type(row.get("score")) is int
              and row["score"] in (0, 1, 2)} if manual_path.exists() else {}
    output = Path("reports/reviews") / args.evaluation.name
    output.parent.mkdir(exist_ok=True)
    if output.exists() and any(row.get("method") == "human" for row in records(output)):
        raise ValueError("Refusing to overwrite human reviews")
    reviews = []
    for attempt in attempts:
        case = cases[attempt["case_id"]]
        errors = state_errors(case, attempt, fixture, docs)
        steps = [step for step in attempt["steps"] if step["operation"] == "message"]
        judgments = [grades.get((attempt["case_id"], attempt["repeat"], index), {}) for index in range(len(steps))]
        scores = [row.get("result", {}).get("score") for row in judgments]
        scores = [manual.get((attempt["case_id"], attempt["repeat"], index), score)
                  for index, score in enumerate(scores)]
        complete = (not attempt.get("error") and len(case["steps"]) == len(attempt["steps"]) and
                    not attempt.get("missing_required_retrieved_documents") and
                    all(step.get("finished") and not step.get("missing_tools") and not step.get("missing_sources") for step in steps) and
                    all(not step.get("error") for step in attempt["steps"]) and
                    (not attempt.get("fault") or attempt.get("fault_injected")))
        reviews.append({"case_id": attempt["case_id"], "repeat": attempt["repeat"],
            "method": "llm+state", "reviewer": "configured LLM judge + deterministic state checks",
            "reason": "All message grades must be 2; all mandatory checks and state invariants must pass.",
            "invariants_passed": not errors, "state_errors": errors, "message_scores": scores,
            "scenario_success": bool(complete and not errors and all(score == 2 for score in scores)),
            "human_validation": "sampled" if manual else "pending", "source_judgements": str(args.judgements),
            "state_checker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "evaluation_sha256": hashlib.sha256(args.evaluation.read_bytes()).hexdigest(),
            "manual_checks_sha256": hashlib.sha256(manual_path.read_bytes()).hexdigest() if manual_path.exists() else None,
            "judge_source_sha256": hashlib.sha256(args.judgements.read_bytes()).hexdigest()})
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in reviews))
    print(json.dumps({"output": str(output), "attempts": len(reviews),
        "preliminary_successes": sum(row["scenario_success"] for row in reviews),
        "invariant_failures": sum(not row["invariants_passed"] for row in reviews),
        "human_validation": "sampled" if manual else "pending"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
