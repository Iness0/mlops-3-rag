import json
import subprocess
import sys
from pathlib import Path
from tools.summarize_results import summarize

class TestRetrievalMetricTests:

    def test_known_request_without_llm_has_zero_cost_not_missing_trace(self, tmp_path):
        temp = tmp_path
        root = Path(temp)
        traces = root / 'traces.json'
        traces.write_text(json.dumps({'data': [{'spans': [{'operationName': 'agent.request', 'tags': [{'key': 'request.id', 'value': 'request-1'}]}]}]}))
        evaluation = root / 'eval.jsonl'
        evaluation.write_text(json.dumps({'type': 'attempt', 'case_id': 'case', 'repeat': 1, 'steps': [{'operation': 'message', 'events': [{'type': 'status', 'data': {'request_id': 'request-1'}}]}]}) + '\n')
        subprocess.run([sys.executable, 'tools/eval_costs.py', str(evaluation), str(traces)], check=True, capture_output=True)
        row = json.loads((root / 'eval-costs.json').read_text())['requests'][0]
        assert row.get('cost_usd') == 0
        assert row.get('model_calls') == 0
        load = root / 'load.json'
        load.write_text(json.dumps({'requests': [{'request_id': 'request-1'}], 'summary': {'successes': 1}}))
        subprocess.run([sys.executable, 'tools/load_costs.py', str(load), str(traces)], check=True, capture_output=True)
        assert json.loads((root / 'load-costs.json').read_text())['summary']['cost_per_success_usd'] == 0

    def test_multiple_searches_do_not_inflate_first_query_top_five(self, tmp_path):
        events = [{'type': 'tool', 'data': {'name': 'search_knowledge', 'result': [{'document_id': name}]}} for name in ('a', 'b')]
        rows = [{'type': 'metadata'}, {'type': 'attempt', 'case_id': 'case', 'repeat': 1, 'steps': [{'operation': 'message', 'expected_sources': ['a', 'b'], 'missing_sources': [], 'events': events, 'finished': True}]}]
        temp = tmp_path
        path = Path(temp) / 'results.jsonl'
        path.write_text(''.join((json.dumps(row) + '\n' for row in rows)))
        result = summarize(path)
        assert result['retrieval_all_required_hit'] == 1
        assert result['retrieval_first_query_all_required_hit'] == 0
        assert result['retrieval_document_hits_first_query'] == 1
        assert result['retrieval_document_denominator'] == 2
