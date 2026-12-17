import hashlib
import json
from pathlib import Path

import pytest
from tools import judge


@pytest.fixture
def saved_judgements(tmp_path):
    path = tmp_path / 'judgements.jsonl'
    metadata = {'type':'metadata','model':'test:free','source_sha256':'source-hash',
                'judge_code_sha256':hashlib.sha256(Path(judge.__file__).read_bytes()).hexdigest(),
                'prompt_version':judge.PROMPT_VERSION,'system_prompt':judge.SYSTEM,'reasoning_enabled':True}
    rows = [metadata, {'type':'judgement','case_id':'a','repeat':1,'message_index':0,'result':{'score':2}},
            {'type':'judgement','case_id':'b','repeat':1,'message_index':0,'error':'HTTPStatusError'}]
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    return path


def test_resume_skips_only_successfully_graded_answers(saved_judgements):
    assert judge.completed_checks(saved_judgements,'source-hash','test:free') == {('a',1,0)}


def test_resume_rejects_different_source(saved_judgements):
    with pytest.raises(ValueError,match='source'):
        judge.completed_checks(saved_judgements,'different-hash','test:free')


def test_resume_rejects_different_judge(saved_judgements):
    with pytest.raises(ValueError,match='configuration'):
        judge.completed_checks(saved_judgements,'source-hash','other:free')


def test_batch_results_are_bound_by_id_when_model_reorders_them():
    rows = [{'id':'second','score':0,'reason':'Contradiction','missing_facts':['limit'],'unsupported_claims':[]},
            {'id':'first','score':2,'reason':'Supported','missing_facts':[],'unsupported_claims':[]}]
    result = judge.validate_batch(json.dumps({'judgements':rows}),{'first','second'})
    assert result['first']['score'] == 2
    assert result['second']['score'] == 0


@pytest.mark.parametrize('identifiers',[['first','first'],['first','unknown']])
def test_batch_duplicate_or_unknown_ids_are_rejected(identifiers):
    rows = [dict(id=identifier,score=2,reason='Supported',missing_facts=[],unsupported_claims=[]) for identifier in identifiers]
    with pytest.raises(ValueError,match='bindings'):
        judge.validate_batch(json.dumps({'judgements':rows}),{'first','second'})
