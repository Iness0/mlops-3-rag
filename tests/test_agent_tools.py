import pytest
import asyncio
import json
import os
from unittest.mock import patch
import httpx
from app.agent import execute_tool, generate, open_model_stream
from opentelemetry import trace

class TestAgentToolTests:

    def test_model_cannot_choose_service_for_proposal(self):
        payload = '{"service_id":"upload","subject":"Problem","description":"Search failed"}'
        with patch('app.agent.requests_store.propose') as propose:
            result = self.run_tool('prepare_ticket', payload)
        assert 'error' in result
        propose.assert_not_called()

    def test_proposal_service_comes_from_validated_user_selection(self):

        async def run():
            return await execute_tool('prepare_ticket', '{"subject":"Problem","description":"Search failed"}', {'user_id': 'alice', 'tenant_id': 'aurora', 'role': 'user'}, 'Bearer test', 'conversation', None, {'_selected_service': 'search'})
        with patch('app.agent.requests_store.propose', side_effect=lambda identity, conversation, payload: dict(payload, proposal_id='test', status='awaiting_confirmation')):
            assert asyncio.run(run()).get('service_id') == 'search'

    def test_status_always_reads_account_before_service(self):
        calls = []

        async def tool(name, *args):
            calls.append(name)
            if name == 'get_account':
                return {'region': 'us', 'tenant_id': 'aurora'}
            return {'service_id': 'auth', 'region': 'us', 'status': 'outage', 'incident_id': 'INC-test'}
        requests = []

        def handler(request):
            requests.append(1)
            delta = {'tool_calls': [{'index': 0, 'id': 'status-1', 'function': {'name': 'get_service_status', 'arguments': '{"service_id":"auth"}'}}]} if len(requests) == 1 else {'content': 'ok'}
            return httpx.Response(200, text='data: ' + json.dumps({'choices': [{'delta': delta}]}) + '\n\ndata: [DONE]\n\n')
        client = httpx.AsyncClient
        config = {'model': 'test:free', 'version': 'test', 'temperature': 0, 'max_model_calls': 2, 'max_input_characters': 10000, 'max_output_tokens': 30, 'max_model_attempts': 1, 'max_tool_calls': 4, 'max_repeated_tool_calls': 2}

        async def run():
            return [item async for item in generate([{'role': 'user', 'content': 'Работает ли вход?'}], {'user_id': 'alice', 'tenant_id': 'aurora'}, 'Bearer test', 'conversation', None, config, trace.get_current_span())]
        with patch.dict(os.environ, {'OPENROUTER_API_KEY': 'test', 'OPENROUTER_MODEL': 'test:free'}), patch('app.agent.httpx.AsyncClient', side_effect=lambda **kw: client(transport=httpx.MockTransport(handler), **kw)), patch('app.agent.execute_tool', side_effect=tool):
            events = asyncio.run(run())
        assert calls == ['get_account', 'get_service_status']
        assert [value['name'] for kind, value in events if kind == 'tool'] == calls

    def test_last_model_call_reserves_answer_instead_of_more_tools(self):
        bodies = []

        def handler(request):
            bodies.append(json.loads(request.content))
            chunk = {'choices': [{'delta': {'content': 'Недостаточно данных'}}]}
            return httpx.Response(200, text='data: ' + json.dumps(chunk) + '\n\ndata: [DONE]\n\n')
        original_client = httpx.AsyncClient
        config = {'model': 'test:free', 'version': 'test', 'temperature': 0, 'max_model_calls': 1, 'max_input_characters': 1000, 'max_output_tokens': 30, 'max_model_attempts': 1}

        async def run():
            return [item async for item in generate([{'role': 'user', 'content': 'question'}], {}, 'Bearer test', 'conversation', None, config, trace.get_current_span())]
        with patch.dict(os.environ, {'OPENROUTER_API_KEY': 'test', 'OPENROUTER_MODEL': 'test:free'}), patch('app.agent.httpx.AsyncClient', side_effect=lambda **kw: original_client(transport=httpx.MockTransport(handler), **kw)):
            assert asyncio.run(run()) == [('text', 'Недостаточно данных')]
        assert bodies[0]['tool_choice'] == 'none'

    def test_domain_result_contract_and_tenant_are_validated(self):
        account = {'tenant_id': 'aurora', 'name': 'Aurora', 'plan': 'Team', 'region': 'eu', 'storage_used_gib': 480, 'storage_limit_gib': 500}
        original_client = httpx.AsyncClient
        for result in ({'unexpected': True}, dict(account, tenant_id='borealis'), account):
            transport = httpx.MockTransport(lambda request: httpx.Response(200, json=result))
            with patch('app.agent.httpx.AsyncClient', side_effect=lambda **kw: original_client(transport=transport, **kw)):
                actual = self.run_tool('get_account', '{}')
            assert ('error' in actual) == (result != account)

    def test_model_retries_server_errors_without_paid_calls(self):

        async def run():
            responses = iter([httpx.Response(503), httpx.Response(200)])
            async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: next(responses))) as client:
                with patch('app.agent.asyncio.sleep', return_value=None):
                    response, retries = await open_model_stream(client, {}, 'test-key')
                assert (response.status_code, retries) == (200, 1)
                await response.aclose()
        asyncio.run(run())

    def run_tool(self, name, arguments):
        return asyncio.run(execute_tool(name, arguments, {'user_id': 'alice', 'tenant_id': 'aurora', 'role': 'user'}, 'Bearer test', 'conversation', None, {'search_top_k': 5}))

    def test_unknown_tool_and_extra_identity_are_rejected(self):
        assert 'error' in self.run_tool('shell', '{"command": "id"}')
        assert 'error' in self.run_tool('get_account', '{"tenant_id": "borealis"}')
        assert 'error' in self.run_tool('get_service_status', '{"service_id": "../../other"}')

    def test_malformed_arguments_are_controlled(self):
        assert 'error' in self.run_tool('search_knowledge', 'not-json')
        assert 'error' in self.run_tool('get_ticket', '{}')

    def test_model_retries_rate_limit_without_paid_calls(self):
        attempts = []

        def handler(request):
            attempts.append(request)
            if len(attempts) < 3:
                return httpx.Response(429, headers={'Retry-After': '0'})
            return httpx.Response(200, text='ok')

        async def run():
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                response, retries = await open_model_stream(client, {}, 'test-key')
                await response.aclose()
                assert (response.status_code, retries) == (200, 2)
        asyncio.run(run())
        assert len(attempts) == 3

    def test_model_timeout_has_bounded_retries(self):
        calls = []

        def handler(request):
            calls.append(1)
            raise httpx.ConnectTimeout('simulated')

        async def run():
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                with patch('app.agent.asyncio.sleep', return_value=None):
                    with pytest.raises(RuntimeError):
                        await open_model_stream(client, {}, 'test-key')
        asyncio.run(run())
        assert len(calls) == 3


@pytest.mark.parametrize('name,arguments,result', [
    ('get_ticket', '{"ticket_id":"T-requested"}', {'ticket_id':'T-other','user_id':'alice','tenant_id':'aurora',
        'service_id':'search','subject':'Subject','description':'Details','priority':'normal','status':'open'}),
    ('get_service_status', '{"service_id":"search"}', {'service_id':'upload','region':'eu','status':'up',
        'incident_id':None,'description':'Healthy'}),
])
async def test_domain_result_must_match_requested_resource(name, arguments, result, identity, monkeypatch):
    original_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, 'AsyncClient', lambda **kw: original_client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=result)), **kw))
    actual = await execute_tool(name, arguments, identity, 'Bearer test', 'conversation', None, {})
    assert actual == {'error': 'Domain service returned a different resource'}


def test_every_tool_has_arguments_and_success_or_error_result_schemas():
    from app.agent import SCHEMAS, tool_contracts
    contracts = tool_contracts()
    assert contracts.keys() == SCHEMAS.keys() | {'create_ticket'}
    for contract in contracts.values():
        assert contract['arguments']['type'] == 'object'
        assert len(contract['result']['anyOf']) == 2
        assert 'ToolError' in contract['result']['$defs']


@pytest.mark.parametrize('ending', ['', 'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\n'])
async def test_partial_provider_stream_is_not_a_completed_answer(ending, monkeypatch):
    chunks = 'data: {"choices":[{"delta":{"content":"Partial answer"}}]}\n\n' + ending
    original_client = httpx.AsyncClient
    monkeypatch.setenv('OPENROUTER_API_KEY', 'test-only')
    monkeypatch.setenv('OPENROUTER_MODEL', 'test:free')
    monkeypatch.setattr(httpx, 'AsyncClient', lambda **kw: original_client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, text=chunks)), **kw))
    config = {'model':'test:free','version':'test','temperature':0,'max_model_calls':1,
              'max_input_characters':10000,'max_output_tokens':30,'max_model_attempts':1}
    received = []
    with pytest.raises(RuntimeError, match='completion|output limit'):
        async for event in generate([{'role':'user','content':'question'}], {}, 'Bearer test',
                                    'conversation', None, config, trace.get_current_span()):
            received.append(event)
    assert received == [('text', 'Partial answer')]
