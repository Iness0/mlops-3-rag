import argparse
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path


def records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def percentile(values, q):
    ordered = sorted(values)
    return ordered[max(0,math.ceil(len(ordered)*q)-1)] if ordered else None


def distribution(values):
    values = [value for value in values if value is not None]
    return {'n':len(values),'p50':statistics.median(values) if values else None,
            'p95':percentile(values,.95),'min':min(values) if values else None,'max':max(values) if values else None}


def known_sum(rows, field):
    return sum(row[field] for row in rows) if rows and all(row.get(field) is not None for row in rows) else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest',type=Path,default=Path('reports/results/experiment-v8.json'))
    parser.add_argument('--traces',type=Path,required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    by_request = {}
    for trace in json.loads(args.traces.read_text())['data']:
        tagged = [(span,{tag['key']:tag['value'] for tag in span.get('tags',[])}) for span in trace['spans']]
        root = next(((span,tags) for span,tags in tagged if span['operationName']=='agent.request'),None)
        if root and root[1].get('request.id'):
            by_request[root[1]['request.id']] = (trace,root,tagged)
    output = {'manifest':str(args.manifest),'trace_export':str(args.traces),'configurations':{},'loads':{},'traces':{}}
    scenarios = {row['case_id']:row for path in ('data/cases_eval.jsonl','data/cases_extra.jsonl') for row in records(path)}
    manual_file = Path('reports/manual_checks.jsonl')
    output['human_review'] = {'file':str(manual_file),'present':manual_file.exists(),'rows':len(records(manual_file)) if manual_file.exists() else 0,'status':'pending'}
    for name,evaluation in manifest['evaluation_files'].items():
        path = Path(evaluation)
        data = records(path)
        attempts = [row for row in data if row.get('type')=='attempt']
        steps = [step for row in attempts for step in row['steps'] if step['operation']=='message']
        reviews = records(Path('reports/reviews')/path.name)
        by_key = {(row['case_id'],row['repeat']):row for row in reviews}
        judged = []
        for attempt in attempts:
            messages = [step for step in attempt['steps'] if step['operation']=='message']
            for index,step in enumerate(messages):
                judged.append((attempt,step,by_key[(attempt['case_id'],attempt['repeat'])]['message_scores'][index]))
        costs = json.loads(path.with_name(path.stem+'-costs.json').read_text())
        cost_rows = costs['requests']
        judge_rows = [row for row in records(manifest['final_judge_files'][name]) if row.get('type')=='judgement']
        request_ids = {row['judge_request_id'] for row in judge_rows}
        usage = {row['judge_request_id']:row['usage'] for row in judge_rows if row.get('usage') is not None}
        grouped = {}
        for row in reviews:
            grouped.setdefault(row['case_id'],[]).append(row['scenario_success'])
        memory = [row for row in reviews if any(step['operation'] in ('remember','update_memory','delete_memory') for step in scenarios[row['case_id']]['steps'])]
        source_answers = [(attempt,step,score) for attempt,step,score in judged if step.get('expected_sources')]
        tool_steps = [(attempt,step,score) for attempt,step,score in judged if step.get('required_tools')]
        successes = sum(row['scenario_success'] for row in reviews)
        per_repeat = {str(repeat):{'successes':sum(row['scenario_success'] for row in reviews if row['repeat']==repeat),
                                 'attempts':sum(row['repeat']==repeat for row in reviews)} for repeat in (1,2)}
        output['configurations'][name] = {'evaluation':evaluation,'attempts':len(attempts),'messages':len(steps),
            'completed_messages':sum(step.get('finished') is True for step in steps),
            'full_successes':successes,'full_denominator':len(reviews),'repeat_results':per_repeat,
            'cases_with_different_repeat_outcomes':[case for case,values in grouped.items() if len(set(values))>1],
            'answer_scores':dict(Counter(str(score) for _,_,score in judged)),
            'fully_correct_grounded_source_answers':sum(score==2 and not step.get('missing_sources') for _,step,score in source_answers),
            'source_answer_denominator':len(source_answers),
            'required_tool_messages_complete_and_correct':sum(score==2 and not step.get('missing_tools') and by_key[(attempt['case_id'],attempt['repeat'])]['invariants_passed'] for attempt,step,score in tool_steps),
            'required_tool_messages_denominator':len(tool_steps),
            'memory_successes':sum(row['scenario_success'] for row in memory),'memory_denominator':len(memory),
            'memory_case_ids':sorted({row['case_id'] for row in memory}),
            'invariant_failures':sum(not row['invariants_passed'] for row in reviews),
            'ttft_ms':distribution([step.get('ttft_ms') for step in steps]),'duration_ms':distribution([step.get('duration_ms') for step in steps]),
            'answer_characters':distribution([len(step.get('answer','')) for step in steps]),
            'prompt_tokens':known_sum(cost_rows,'prompt_tokens'),'completion_tokens':known_sum(cost_rows,'completion_tokens'),
            'model_calls':known_sum(cost_rows,'model_calls'),'provider_requests':known_sum(cost_rows,'provider_requests'),
            'cost_usd':costs['summary']['total_cost_usd'],
            'cost_per_success_usd':costs['summary']['total_cost_usd']/successes if costs['summary']['total_cost_usd'] is not None and successes else None,
            'judge':{'graded_messages':sum('result' in row for row in judge_rows),'errors':sum('error' in row for row in judge_rows),
                'batches':len(request_ids),'usage_available_batches':len(usage),
                'prompt_tokens':sum(item['prompt_tokens'] for item in usage.values()),
                'completion_tokens':sum(item['completion_tokens'] for item in usage.values()),
                'cost_usd':sum(item['cost'] for item in usage.values()) if len(usage)==len(request_ids) and all('cost' in item for item in usage.values()) else None}}
    if manual_file.exists():
        from tools.release_check import validate_manual_checks
        paths = [Path(path) for path in manifest['evaluation_files'].values()]
        metadata = [{'_automated_reviews': records(Path('reports/reviews') / path.name)} for path in paths]
        validate_manual_checks(paths, metadata)
        manual_rows = records(manual_file)
        output['human_review'].update({
            'status': 'validated',
            'reviewers': sorted({row['reviewer'] for row in manual_rows}),
            'disagreements': [{key: row[key] for key in ('source', 'case_id', 'repeat', 'message_index', 'judge_score', 'score', 'reason')}
                              for row in manual_rows if row['judge_score'] != row['score']],
            'sha256': hashlib.sha256(manual_file.read_bytes()).hexdigest()})
    output['full_success_delta_percentage_points'] = 100*(output['configurations']['candidate']['full_successes']/output['configurations']['candidate']['full_denominator']-output['configurations']['baseline']['full_successes']/output['configurations']['baseline']['full_denominator'])
    mixtures = []
    for concurrency,source in manifest['canonical_load_files'].items():
        payload = json.loads(Path(source).read_text())
        rows = payload['requests']
        assert len(rows)==30 and len({row['request_id'] for row in rows})==30
        mixtures.append([row['case_id'] for row in rows])
        assert payload['app_sha256']==manifest['app_sha256']
        events,states,sizes,missing = [],Counter(),[],[]
        for row in rows:
            trace = by_request.get(row['request_id'])
            if trace is None:
                missing.append(row['request_id']);continue
            _,(_,root),spans = trace
            states[root.get('request.state','unknown')] += 1
            if row['success']:
                sizes.append(root.get('response.characters'))
            for span,tags in spans:
                if span['operationName']=='llm.call':
                    events.extend([(span['startTime'],1),(span['startTime']+span['duration'],-1)])
        active,maximum = 0,0
        for _,delta in sorted(events):
            active += delta
            maximum = max(maximum,active)
        costs = json.loads(Path(source).with_name(Path(source).stem+'-costs.json').read_text())
        warmup = payload['warmup']
        warm_trace = by_request.get(warmup.get('request_id'))
        warm_usage = [tags for span,tags in warm_trace[2] if span['operationName']=='llm.call'] if warm_trace else []
        output['loads'][concurrency] = {'file':source,**payload['summary'],'warmup_success':warmup['success'],
            'terminal_states':dict(states),'missing_traces':missing,'max_observed_llm_in_flight':maximum,
            'error_types':dict(Counter(row.get('error','unknown') for row in rows if not row['success'])),
            'successful_response_characters':distribution(sizes),'costs':costs['summary'],
            'warmup_model_calls':len(warm_usage) if warm_trace else None,
            'warmup_prompt_tokens':known_sum(warm_usage,'llm.usage.prompt_tokens'),
            'warmup_completion_tokens':known_sum(warm_usage,'llm.usage.completion_tokens')}
    assert all(mixture==mixtures[0] for mixture in mixtures)
    output['load_mixture_identical'] = True
    def select_request(evaluation,case_id,repeat=1):
        attempt = next(row for row in records(evaluation) if row.get('case_id')==case_id and row.get('repeat')==repeat)
        step = next(step for step in attempt['steps'] if step['operation']=='message')
        return next(event['data']['request_id'] for event in step['events'] if event['type']=='status')
    selected = {'ordinary':select_request(manifest['evaluation_files']['baseline'],'eval-01'),
                'multiple_tools':select_request(manifest['evaluation_files']['candidate'],'eval-08')}
    for kind in ('retry','limit','cancel'):
        demo = json.loads(Path(f'reports/results/trace-{kind}-v8.json').read_text())
        selected[kind] = next(event['data']['request_id'] for event in demo['events'] if event['type']=='status')
    for name,request_id in selected.items():
        trace,(_,root),spans = by_request[request_id]
        ordered = sorted(spans,key=lambda item:item[0]['startTime'])
        output['traces'][name] = {'trace_id':trace['traceID'],'request_id':request_id,'state':root.get('request.state'),
            'duration_ms':root.get('request.duration_ms'),'operations':[span['operationName'] for span,_ in ordered],
            'llm_retries':[tags.get('llm.retries') for span,tags in ordered if span['operationName']=='llm.call'],
            'history_messages':next((tags.get('history.messages') for span,tags in ordered if span['operationName']=='request.history'),None),
            'memory_records':next((len(json.loads(tags['memory.results'])) for span,tags in ordered if span['operationName']=='request.memory' and 'memory.results' in tags),None)}
    output['case_files_sha256'] = {str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in (Path('data/cases_eval.jsonl'),Path('data/cases_extra.jsonl'))}
    final_judges = {str(Path(path)) for path in manifest['final_judge_files'].values()}
    calibration_requests, calibration_usage = set(), {}
    calibration_files = []
    calibration_archive = Path('reports/results/judge-calibration-v8.json')
    archived = json.loads(calibration_archive.read_text())['runs'] if calibration_archive.exists() else []
    calibration_runs = {run['original_path']: run['records'] for run in archived}
    for path in sorted(Path('reports/judgements').glob('*-20261217T*.jsonl')):
        if str(path) not in final_judges:
            calibration_runs[str(path)] = records(path)
    for source, rows in sorted(calibration_runs.items()):
        calibration_files.append(source)
        for index, row in enumerate(rows):
            if row.get('type') != 'judgement':
                continue
            identifier = (source, row.get('judge_request_id', str(index)))
            calibration_requests.add(identifier)
            if row.get('usage') is not None:
                calibration_usage[identifier] = row['usage']
    output['judge_calibration_and_aborted_runs'] = {
        'archive':str(calibration_archive) if calibration_archive.exists() else None,
        'original_files':calibration_files,'logical_requests_or_batches':len(calibration_requests),
        'usage_available':len(calibration_usage),'without_usage':len(calibration_requests)-len(calibration_usage),
        'reported_prompt_tokens_sum':sum(item.get('prompt_tokens',0) for item in calibration_usage.values()),
        'reported_completion_tokens_sum':sum(item.get('completion_tokens',0) for item in calibration_usage.values()),
        'reported_cost_usd_sum':sum(item.get('cost',0) for item in calibration_usage.values() if item.get('cost') is not None),
        'total_cost_known':len(calibration_requests)==len(calibration_usage),
        'scope':'Only 2026-12-17 non-final judge runs; batch usage counted once; failed HTTP requests may have no usage.'}
    target = args.manifest.with_name('final-summary-v8.json')
    target.write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
    print(f'Saved {target}')
    print(json.dumps({name:{key:value[key] for key in ('full_successes','full_denominator','memory_successes','memory_denominator','prompt_tokens','completion_tokens','provider_requests')} for name,value in output['configurations'].items()},ensure_ascii=False))
    print('Observed LLM concurrency:',{name:value['max_observed_llm_in_flight'] for name,value in output['loads'].items()})


if __name__ == '__main__':
    main()
