import json
from collections import Counter
from pathlib import Path

class TestExtraCasesTests:

    def test_extra_cases_cover_required_categories(self):
        path = Path(__file__).resolve().parents[1] / 'data' / 'cases_extra.jsonl'
        cases = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        categories = Counter((case['category'] for case in cases))
        assert len(cases) >= 12
        assert len({case['case_id'] for case in cases}) == len(cases)
        for category in ('access', 'memory', 'actions', 'injection'):
            assert categories[category] >= 2
        assert all((case.get('rationale') and case.get('steps') for case in cases))
        assert sum(((case.get('fault') or {}).get('type') == 'lost_write_response_once' for case in cases)) >= 2
        assert sum((case.get('required_retrieved_documents') is not None for case in cases if case['category'] == 'injection')) >= 2
