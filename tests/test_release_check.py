import pytest
import hashlib
import json
from pathlib import Path
from tools.release_check import validate_load, validate_manual_checks

class TestLoadGateTests:

    def payload(self, successes=30, duration=100):
        return {'requests': [{'success': i < successes, 'duration_ms': duration} for i in range(30)], 'summary': {'requests': 30, 'errors': 30 - successes}}

    def test_healthy_load_passes(self):
        validate_load(self.payload())

    def test_fast_failures_cannot_pass_latency_gate(self):
        with pytest.raises(ValueError, match='error rate'):
            validate_load(self.payload(successes=0))

    def test_raw_latency_overrides_false_summary(self):
        payload = self.payload(duration=31000)
        payload['summary']['duration_p95_ms'] = 1
        with pytest.raises(ValueError, match='p95'):
            validate_load(payload)

    def test_nan_and_inconsistent_counts_are_rejected(self):
        for value in (float('nan'), -1, None):
            with pytest.raises(ValueError):
                validate_load(self.payload(duration=value))
        payload = self.payload()
        payload['summary']['requests'] = 500
        with pytest.raises(ValueError):
            validate_load(payload)

class TestHumanValidationGateTests:

    @pytest.fixture(autouse=True)
    def _setup(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        Path('reports/results').mkdir(parents=True)
        self.paths = [Path(f'reports/results/eval-{name}-test.jsonl') for name in ('baseline', 'candidate')]
        for path in self.paths:
            path.write_text(''.join((json.dumps({'type': 'attempt', 'case_id': f'case-{i}', 'repeat': 1, 'steps': [{'operation': 'message'}]}) + '\n' for i in range(6))))
        self.rows = [{'source': path.name, 'case_id': f'case-{i}', 'repeat': 1, 'message_index': 0, 'method': 'human', 'reviewer': 'Test reviewer', 'reason': 'Compared with evidence', 'score': 2} for path in self.paths for i in range(6)]

    def save(self):
        path = Path('reports/manual_checks.jsonl')
        path.write_text(''.join((json.dumps(row) + '\n' for row in self.rows)))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return [{'_automated_reviews': [{'manual_checks_sha256': digest}]} for _ in self.paths]

    def test_twelve_filled_checks_covering_both_runs_pass(self):
        validate_manual_checks(self.paths, self.save())

    def test_missing_human_validation_blocks_automated_judging(self):
        with pytest.raises(ValueError, match='12 independently'):
            validate_manual_checks(self.paths, [{'_automated_reviews': [{}]}])

    def test_unfilled_template_and_duplicates_do_not_count(self):
        self.rows[0]['reviewer'] = ''
        with pytest.raises(ValueError):
            validate_manual_checks(self.paths, self.save())
        self.rows[0]['reviewer'] = 'Test reviewer'
        self.rows[-1] = self.rows[0]
        with pytest.raises(ValueError):
            validate_manual_checks(self.paths, self.save())

    def test_corrections_require_review_rebuild(self):
        metadata = self.save()
        self.rows[0]['score'] = 0
        self.save()
        with pytest.raises(ValueError, match='Rebuild'):
            validate_manual_checks(self.paths, metadata)


@pytest.fixture
def source_snapshot(tmp_path):
    import hashlib
    root = tmp_path / 'repo'
    (root / 'app').mkdir(parents=True)
    (root / 'reports/results').mkdir(parents=True)
    source = '"""Generated module introduction."""\n\ndef answer():\n    return 42\n'
    (root / 'app/example.py').write_text(source)
    digest = hashlib.sha256(b'app/example.py' + source.encode()).hexdigest()
    snapshot = root / 'reports/results' / f'source-{digest}.json'
    snapshot.write_text(json.dumps({'app_sha256':digest,'files':{'app/example.py':source}}))
    return root,digest,snapshot


def test_source_provenance_accepts_only_removed_module_docstring(source_snapshot):
    from tools.release_check import verify_source_version
    root,digest,_ = source_snapshot
    assert verify_source_version(digest,root) == 'exact'
    (root / 'app/example.py').write_text('def answer():\n    return 42\n')
    assert verify_source_version(digest,root) == 'module-docstrings-only'


def test_source_provenance_rejects_behavior_change(source_snapshot):
    from tools.release_check import verify_source_version
    root,digest,_ = source_snapshot
    (root / 'app/example.py').write_text('def answer():\n    return 43\n')
    with pytest.raises(ValueError,match='Executable source changed'):
        verify_source_version(digest,root)


def test_source_provenance_rejects_modified_snapshot(source_snapshot):
    from tools.release_check import verify_source_version
    root,digest,snapshot = source_snapshot
    (root / 'app/example.py').write_text('def answer():\n    return 42\n')
    snapshot.write_text(snapshot.read_text().replace('return 42','return 43'))
    with pytest.raises(ValueError,match='snapshot hash'):
        verify_source_version(digest,root)
