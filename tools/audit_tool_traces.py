import argparse
import json
from pathlib import Path

from app.agent import SCHEMAS


def decode(value):
    for _ in range(2):
        if isinstance(value, str):
            value = json.loads(value)
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('evaluation', type=Path)
    parser.add_argument('trace_exports', nargs='+', type=Path)
    args = parser.parse_args()
    by_request = {}
    for path in args.trace_exports:
        for trace in json.loads(path.read_text())['data']:
            spans = [(span, {tag['key']:tag['value'] for tag in span.get('tags',[])}) for span in trace['spans']]
            root = next((tags for span,tags in spans if span['operationName'] == 'agent.request'), None)
            if root and root.get('request.id'):
                by_request[root['request.id']] = spans
    identities = {row['user_id']:row for row in json.loads(Path('data/service_state.json').read_text())['identities']}
    checks, missing = [], []
    for line in args.evaluation.read_text().splitlines():
        attempt = json.loads(line)
        if attempt.get('type') != 'attempt':
            continue
        for step in attempt['steps']:
            if step['operation'] != 'message':
                continue
            request_id = next((event['data']['request_id'] for event in step.get('events',[]) if event['type'] == 'status'), None)
            if request_id not in by_request:
                missing.append({'case_id':attempt['case_id'],'repeat':attempt['repeat'],'request_id':request_id})
                continue
            identity = identities[step['user_id']]
            for span,tags in sorted(by_request[request_id], key=lambda item:item[0]['startTime']):
                if not span['operationName'].startswith('tool.'):
                    continue
                name = span['operationName'][5:]
                row = {'case_id':attempt['case_id'],'repeat':attempt['repeat'],'request_id':request_id,
                       'tool':name,'arguments_valid':False,'result_binding_valid':False,'controlled_error':False}
                try:
                    arguments = decode(tags['tool.arguments'])
                    result = decode(tags['tool.result'])
                    SCHEMAS[name][0].model_validate(arguments)
                    row.update(arguments=arguments, arguments_valid=True)
                    if isinstance(result,dict) and 'error' in result:
                        row.update(controlled_error=True,result_binding_valid=True)
                    else:
                        if name == 'get_ticket':
                            assert result['ticket_id'] == arguments['ticket_id']
                            assert result['tenant_id'] == identity['tenant_id']
                            assert identity['role'] == 'operator' or result['user_id'] == identity['user_id']
                        elif name == 'get_account':
                            assert result['tenant_id'] == identity['tenant_id']
                        elif name == 'get_service_status':
                            assert result['service_id'] == arguments['service_id']
                        elif name == 'prepare_ticket':
                            for key,value in arguments.items():
                                assert result[key] == value
                        row['result_binding_valid'] = True
                except (KeyError,ValueError,TypeError,AssertionError) as exc:
                    row['error'] = type(exc).__name__
                checks.append(row)
    report = {'evaluation':str(args.evaluation),'trace_exports':[str(path) for path in args.trace_exports],
              'calls':len(checks),'valid_arguments':sum(row['arguments_valid'] for row in checks),
              'valid_result_bindings':sum(row['result_binding_valid'] for row in checks),
              'controlled_errors':sum(row['controlled_error'] for row in checks),
              'missing_traces':missing,'checks':checks,
              'scope':'Schema and identity/resource/payload binding; necessity and answer semantics require scenario grades.'}
    target = args.evaluation.with_name(args.evaluation.stem + '-tool-audit.json')
    target.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({key:value for key,value in report.items() if key not in ('checks','trace_exports','scope')},ensure_ascii=False))


if __name__ == '__main__':
    main()
