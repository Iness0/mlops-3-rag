import json
import sys
from collections import Counter
from pathlib import Path

RESULTS = Path("reports/results")


def load_run(config):
    paths = sorted(RESULTS.glob(f"eval-{config}-*.jsonl"), key=lambda path: path.stat().st_mtime)
    if not paths:
        raise ValueError(f"No evaluation results for {config}")
    path = paths[-1]
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    metadata = next((item for item in records if item.get("type") == "metadata"), {})
    attempts = [item for item in records if item.get("type") == "attempt"]
    expected = [json.loads(line)["case_id"] for source in ("data/cases_eval.jsonl", "data/cases_extra.jsonl")
                for line in Path(source).read_text(encoding="utf-8").splitlines() if line.strip()]
    counts = Counter(item["case_id"] for item in attempts)
    if any(counts[case_id] < 2 for case_id in expected):
        raise ValueError(f"{path}: fewer than two attempts for every scenario")
    review_path = Path("reports/reviews") / (path.stem + ".jsonl")
    if not review_path.exists():
        raise ValueError(f"{path}: independent human review file is missing ({review_path})")
    reviews = [json.loads(line) for line in review_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_attempt = {(review.get("case_id"), review.get("repeat")): review for review in reviews}
    judged = [by_attempt.get((item["case_id"], item["repeat"]), {}) for item in attempts]
    if any(item.get("method") != "human" or not item.get("reviewer") or not item.get("reason")
           or item.get("invariants_passed") is not True or not isinstance(item.get("scenario_success"), bool)
           for item in judged):
        raise ValueError(f"{path}: human-reviewed semantics, invariants or scenario outcomes are missing")
    if any(item.get("fault") and not item.get("fault_injected") for item in attempts):
        raise ValueError(f"{path}: one or more requested fault modes were not actually injected")
    return sum(item["scenario_success"] for item in judged) / len(judged), path, metadata


def main():
    try:
        baseline, baseline_path, baseline_metadata = load_run("baseline")
        candidate, candidate_path, candidate_metadata = load_run("candidate")
        for field in ("app_sha256", "corpus_sha256", "cases_sha256", "extra_cases_sha256",
                      "dependency_lock_sha256", "embedding_model", "index_version", "model_override"):
            if baseline_metadata.get(field) != candidate_metadata.get(field):
                raise ValueError(f"Evaluation versions differ in {field}")
        if candidate < baseline - 0.05:
            raise ValueError("Candidate full-scenario success decreased by more than five percentage points")
        for concurrency in (1, 4, 8):
            paths = sorted((path for path in RESULTS.glob(f"load-candidate-c{concurrency}-*.json")
                            if not path.name.endswith("-costs.json")), key=lambda path: path.stat().st_mtime)
            if not paths:
                raise ValueError(f"Missing candidate load result for concurrency {concurrency}")
            summary = json.loads(paths[-1].read_text(encoding="utf-8"))["summary"]
            if summary["requests"] < 30 or summary["duration_p95_ms"] > 30000:
                raise ValueError(f"{paths[-1]}: sample size or p95 criterion not satisfied")
            cost_path = paths[-1].with_name(paths[-1].stem + "-costs.json")
            if not cost_path.exists() or json.loads(cost_path.read_text(encoding="utf-8"))["summary"].get("cost_per_success_usd") != 0:
                raise ValueError(f"{paths[-1]}: zero cost per successful request is not confirmed")
        print(f"Release gate passed: {baseline_path}, {candidate_path}")
    except (OSError, ValueError, KeyError) as exc:
        print(f"Release gate blocked: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
