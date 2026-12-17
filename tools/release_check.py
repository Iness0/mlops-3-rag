import ast
import json
import tomllib
import sys
import math
import hashlib
from collections import Counter
from pathlib import Path

RESULTS = Path("reports/results")


def load_run(config):
    paths = sorted(RESULTS.glob(f"eval-{config}-*.jsonl"))
    if not paths:
        raise ValueError(f"No evaluation results for {config}")
    path = paths[-1]
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    metadata = next((item for item in records if item.get("type") == "metadata"), {})
    attempts = [item for item in records if item.get("type") == "attempt"]
    expected = [json.loads(line)["case_id"] for source in ("data/cases_eval.jsonl", "data/cases_extra.jsonl")
                for line in Path(source).read_text(encoding="utf-8").splitlines() if line.strip()]
    counts = Counter(item["case_id"] for item in attempts)
    pairs = [(item["case_id"], item["repeat"]) for item in attempts]
    if len(set(pairs)) != len(pairs) or set(counts) != set(expected):
        raise ValueError(f"{path}: duplicate attempts or unexpected scenario set")
    if any(len({item["repeat"] for item in attempts if item["case_id"] == case_id}) < 2 for case_id in expected):
        raise ValueError(f"{path}: fewer than two attempts for every scenario")
    review_path = Path("reports/reviews") / (path.stem + ".jsonl")
    if not review_path.exists():
        raise ValueError(f"{path}: scenario review file is missing ({review_path})")
    reviews = [json.loads(line) for line in review_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_attempt = {(review.get("case_id"), review.get("repeat")): review for review in reviews}
    if len(by_attempt) != len(reviews) or set(by_attempt) != set(pairs):
        raise ValueError(f"{review_path}: duplicate or mismatched reviews")
    judged = [by_attempt.get((item["case_id"], item["repeat"]), {}) for item in attempts]
    if any(item.get("method") not in ("human", "llm+state") or not item.get("reviewer") or not item.get("reason")
           or item.get("invariants_passed") is not True or not isinstance(item.get("scenario_success"), bool)
           for item in judged):
        raise ValueError(f"{path}: human-reviewed semantics, invariants or scenario outcomes are missing")
    automated = [item for item in judged if item["method"] == "llm+state"]
    signatures = set()
    attempts_by_key = {(item['case_id'],item['repeat']):item for item in attempts}
    for review in automated:
        count = sum(step['operation'] == 'message' for step in attempts_by_key[(review['case_id'],review['repeat'])]['steps'])
        scores = review.get('message_scores', [])
        if len(scores) != count or any(type(score) is not int or score not in (0,1,2) for score in scores):
            raise ValueError(f'{path}: incomplete semantic review')
        if review.get('state_checker_sha256') != hashlib.sha256(Path('tools/build_reviews.py').read_bytes()).hexdigest():
            raise ValueError(f'{path}: stale state checker review')
        source = Path(review.get("source_judgements", ""))
        if source.parent != Path("reports/judgements") or not source.is_file():
            raise ValueError(f"{path}: judge provenance unavailable")
        judge_metadata = next(json.loads(line) for line in source.read_text().splitlines() if json.loads(line).get('type') == 'metadata')
        signatures.add(json.dumps({key:judge_metadata.get(key) for key in ('model','prompt_version','system_prompt','temperature','reasoning_enabled','max_output_tokens','judge_code_sha256','batch_size')},sort_keys=True))
        if review.get("judge_source_sha256") != hashlib.sha256(source.read_bytes()).hexdigest() or \
           review.get("evaluation_sha256") != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"{path}: stale automated review")
    if len(signatures) > 1:
        raise ValueError(f'{path}: mixed judge configurations')
    metadata['_judge_configuration'] = next(iter(signatures), None)
    metadata["_automated_reviews"] = automated
    for attempt, review in zip(attempts, judged):
        failed = (attempt.get("error") or attempt.get("missing_required_retrieved_documents") or
                  any(step.get("error") or (step.get("operation") == "message" and
                      (not step.get("finished") or step.get("missing_tools") or step.get("missing_sources")))
                      for step in attempt.get("steps", [])))
        if failed and review["scenario_success"]:
            raise ValueError(f"{path}: successful review contradicts mandatory scenario checks")
    if any(item.get("fault") and not item.get("fault_injected") for item in attempts):
        raise ValueError(f"{path}: one or more requested fault modes were not actually injected")
    return sum(item["scenario_success"] for item in judged) / len(judged), path, metadata


def validate_load(payload):
    rows = payload.get("requests", [])
    if len(rows) < 30:
        raise ValueError("Load requires at least 30 raw measurements")
    errors = sum(item.get("success") is not True for item in rows)
    if errors / len(rows) > 0.05:
        raise ValueError("Load error rate exceeds 5%")
    durations = [item.get("duration_ms") for item in rows]
    if any(not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 for value in durations):
        raise ValueError("Load durations are missing or invalid")
    p95 = sorted(durations)[math.ceil(len(rows) * .95) - 1]
    if p95 > 30000:
        raise ValueError("Load p95 exceeds 30 seconds")
    summary = payload["summary"]
    if summary.get("requests") != len(rows) or summary.get("errors") != errors:
        raise ValueError("Load summary disagrees with raw measurements")


def validate_manual_checks(paths, metadata):
    if not any(item.get("_automated_reviews") for item in metadata):
        return
    target = Path("reports/manual_checks.jsonl")
    if not target.is_file():
        raise ValueError("LLM judge requires at least 12 independently completed human checks")
    checked = [json.loads(line) for line in target.read_text().splitlines() if line.strip()]
    by_name = {path.name: path for path in paths}
    seen = set()
    for row in checked:
        name = Path(row.get("source", "")).name
        key = (name, row.get("case_id"), row.get("repeat"), row.get("message_index"))
        if name not in by_name or key in seen or row.get("method") != "human" or \
           not row.get("reviewer") or not row.get("reason") or type(row.get("score")) is not int or row["score"] not in (0, 1, 2):
            raise ValueError("Invalid, duplicate or unfilled human check")
        attempts = [json.loads(line) for line in by_name[name].read_text().splitlines() if line.strip()]
        attempt = next((item for item in attempts if item.get("type") == "attempt" and
                        item.get("case_id") == row.get("case_id") and item.get("repeat") == row.get("repeat")), None)
        messages = [step for step in (attempt or {}).get("steps", []) if step["operation"] == "message"]
        if type(row.get("message_index")) is not int or not 0 <= row["message_index"] < len(messages):
            raise ValueError("Human check refers to an unknown answer")
        answer_hash = row.get('answer_sha256')
        if answer_hash is not None and answer_hash != hashlib.sha256(messages[row['message_index']].get('answer','').encode()).hexdigest():
            raise ValueError('Human check refers to a different answer')
        seen.add(key)
    if len(seen) < 12 or {key[0] for key in seen} != set(by_name):
        raise ValueError("Need 12 human checks covering both configurations")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if any(review.get("manual_checks_sha256") != digest for item in metadata
           for review in item.get("_automated_reviews", [])):
        raise ValueError("Rebuild automated reviews to apply human corrections")


def verify_source_version(expected, root=Path('.')):
    paths = sorted([*(root / 'app').glob('*.py'), *(root / 'domain_service').glob('*.py')])
    current = {str(path.relative_to(root)): path.read_text() for path in paths}
    def digest(files):
        value = hashlib.sha256()
        for name, source in sorted(files.items()):
            value.update(name.encode())
            value.update(source.encode())
        return value.hexdigest()
    if digest(current) == expected:
        return 'exact'
    if not isinstance(expected, str) or len(expected) != 64 or any(c not in '0123456789abcdef' for c in expected):
        raise ValueError('Invalid evaluated source hash')
    snapshot_path = root / 'reports/results' / f'source-{expected}.json'
    if not snapshot_path.is_file():
        raise ValueError('Evaluation results do not describe the current application source')
    snapshot = json.loads(snapshot_path.read_text())
    previous = snapshot['files']
    if snapshot.get('app_sha256') != expected or digest(previous) != expected:
        raise ValueError('Evaluated source snapshot hash mismatch')
    if set(current) != set(previous):
        raise ValueError('Executable source changed: module set differs')
    def executable(source):
        tree = ast.parse(source)
        if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant) and isinstance(tree.body[0].value.value, str):
            tree.body.pop(0)
        return ast.dump(tree, include_attributes=False)
    if any(executable(current[name]) != executable(previous[name]) for name in current):
        raise ValueError('Executable source changed after evaluation')
    return 'module-docstrings-only'


def main():
    try:
        baseline, baseline_path, baseline_metadata = load_run("baseline")
        candidate, candidate_path, candidate_metadata = load_run("candidate")
        validate_manual_checks([baseline_path, candidate_path], [baseline_metadata, candidate_metadata])
        if baseline_metadata.get('_judge_configuration') != candidate_metadata.get('_judge_configuration'):
            raise ValueError('Baseline and candidate were judged with different configurations')
        source_match = verify_source_version(candidate_metadata.get('app_sha256'))
        for name, metadata in (("baseline", baseline_metadata), ("candidate", candidate_metadata)):
            config = tomllib.loads(Path(f"config/{name}.toml").read_text())
            prompt = Path(config['system_prompt_file'])
            if prompt.is_absolute() and prompt.parts[:2] == ('/', 'app'):
                prompt = prompt.relative_to('/app')
            for field, asset in (('prompt_sha256', prompt), ('embedding_config_sha256', Path('config/embedding.toml'))):
                if metadata.get(field) != hashlib.sha256(asset.read_bytes()).hexdigest():
                    raise ValueError(f"Stale evaluation asset: {name}/{asset}")
            if metadata.get("config_sha256") != hashlib.sha256(Path(f"config/{name}.toml").read_bytes()).hexdigest():
                raise ValueError(f"Stale evaluation configuration: {name}")
        for field, source in (("corpus_sha256", "data/knowledge.jsonl"),
                              ("cases_sha256", "data/cases_eval.jsonl"),
                              ("extra_cases_sha256", "data/cases_extra.jsonl"),
                              ("dependency_lock_sha256", "uv.lock")):
            if candidate_metadata.get(field) != hashlib.sha256(Path(source).read_bytes()).hexdigest():
                raise ValueError(f"Evaluation does not match current {source}")
        for field in ("app_sha256", "corpus_sha256", "cases_sha256", "extra_cases_sha256",
                      "dependency_lock_sha256", "embedding_model", "index_version", "model_override",
                      "prompt_sha256", "embedding_config_sha256"):
            if field not in baseline_metadata or field not in candidate_metadata or baseline_metadata[field] != candidate_metadata[field]:
                raise ValueError(f"Evaluation versions differ in {field}")
        if candidate < baseline - 0.05:
            raise ValueError("Candidate full-scenario success decreased by more than five percentage points")
        for concurrency in (1, 4, 8):
            paths = sorted((path for path in RESULTS.glob(f"load-candidate-c{concurrency}-*.json")
                            if not path.name.endswith("-costs.json")))
            if not paths:
                raise ValueError(f"Missing candidate load result for concurrency {concurrency}")
            payload = json.loads(paths[-1].read_text(encoding="utf-8"))
            for field in ("app_sha256", "config_sha256", "model_override", "prompt_sha256", "embedding_config_sha256"):
                if field not in payload or payload[field] != candidate_metadata.get(field):
                    raise ValueError(f"{paths[-1]}: load/evaluation mismatch in {field}")
            validate_load(payload)
            cost_path = paths[-1].with_name(paths[-1].stem + "-costs.json")
            if not cost_path.exists() or json.loads(cost_path.read_text(encoding="utf-8"))["summary"].get("cost_per_success_usd") != 0:
                raise ValueError(f"{paths[-1]}: zero cost per successful request is not confirmed")
        print(f"Release gate passed: {baseline_path}, {candidate_path}; source provenance: {source_match}")
    except (OSError, ValueError, KeyError) as exc:
        print(f"Release gate blocked: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
