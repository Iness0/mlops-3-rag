import pytest
import asyncio
import json
import os
from unittest.mock import patch
import httpx
from opentelemetry import trace
from app import action_policy, agent

class TestActionPolicyTests:

    def test_explicit_services_and_ambiguous_language(self):
        for text, expected in (('поиск не находит файл', 'search'), ('не могу войти', 'auth'), ('загрузка зависла', 'upload'), ('проблема с файлом', None), ('сбой поиска и загрузки', None), ('не могу найти аккаунт', None)):
            assert action_policy.select_service(text) == expected, text
        assert action_policy.select_service('сбой поиска и загрузки', explicit='search') == 'search'
        assert action_policy.select_service('Измени текст: report.csv', inherited='search') == 'search'
        assert not action_policy.is_revision('Не изменяй текст')
        assert not action_policy.is_revision('Уточни статус предложения')
        assert not action_policy.is_revision('Можно ли изменить текст?')
        assert action_policy.is_revision('Пожалуйста, измени текст: report.csv')
        assert action_policy.select_service('Проблема не в поиске') is None

    def run_agent(self, question, delta, *, account_error=False, tool_budget=8, wrong_region=False):
        requests = []
        self.payloads = []
        account = {'tenant_id': 'aurora', 'name': 'Aurora', 'plan': 'Team', 'region': 'eu', 'storage_used_gib': 480, 'storage_limit_gib': 500}

        def handler(request):
            requests.append(request.url.path)
            if request.url.host == 'openrouter.ai':
                chunk = {'choices': [{'delta': delta}]}
                return httpx.Response(200, text='data: ' + json.dumps(chunk) + '\n\ndata: [DONE]\n\n')
            if request.url.path == '/account':
                return httpx.Response(503) if account_error else httpx.Response(200, json=account)
            return httpx.Response(200, json={'service_id': 'auth', 'region': 'us' if wrong_region else 'eu', 'status': 'outage', 'incident_id': 'INC-test', 'description': 'Unavailable'})

        def propose(identity, conversation, payload):
            self.payloads.append(payload)
            return {**payload, 'proposal_id': 'proposal-real', 'status': 'awaiting_confirmation'}
        config = {'model': 'test:free', 'version': 'test', 'temperature': 0, 'max_model_calls': 2, 'max_input_characters': 10000, 'max_output_tokens': 100, 'max_model_attempts': 1, 'max_tool_calls': tool_budget, 'max_repeated_tool_calls': 2}
        original = httpx.AsyncClient

        async def run():
            return [item async for item in agent.generate([{'role': 'user', 'content': question}], {'user_id': 'alice', 'tenant_id': 'aurora', 'role': 'user'}, 'Bearer test', 'conversation', None, config, trace.get_current_span())]
        with patch.dict(os.environ, {'OPENROUTER_API_KEY': 'test', 'OPENROUTER_MODEL': 'test:free'}), patch('app.agent.httpx.AsyncClient', side_effect=lambda **kw: original(transport=httpx.MockTransport(handler), **kw)), patch('app.agent.requests_store.propose', side_effect=propose):
            events = asyncio.run(run())
        return (events, requests)

    def call(self, name, args):
        return {'content': 'Обращение создано: FAKE-TICKET', 'tool_calls': [{'index': 0, 'id': 'call-1', 'function': {'name': name, 'arguments': json.dumps(args)}}]}

    def test_untrusted_creation_preamble_is_never_streamed(self):
        events, _ = self.run_agent('Подготовь обращение: поиск не находит файл', self.call('prepare_ticket', {'subject': 'Problem', 'description': 'Search failed'}))
        text = ''.join((value for kind, value in events if kind == 'text'))
        assert 'FAKE-TICKET' not in text
        assert 'не создано' in text
        assert self.payloads[0]['service_id'] == 'search'

    def test_unknown_service_creates_no_proposal(self):
        events, _ = self.run_agent('Подготовь обращение: проблема с файлом', self.call('prepare_ticket', {'subject': 'Problem', 'description': 'Cannot access a file'}))
        assert self.payloads == []
        assert 'Уточните сервис' in ''.join((value for kind, value in events if kind == 'text'))

    def test_failed_account_blocks_status_http_call(self):
        events, requests = self.run_agent('Сейчас работает вход?', self.call('get_service_status', {'service_id': 'auth'}), account_error=True)
        assert '/services/auth' not in requests
        assert 'FAKE-TICKET' not in ''.join((value for kind, value in events if kind == 'text'))
        result = next((value['result'] for kind, value in events if kind == 'tool' and value['name'] == 'get_service_status'))
        assert result['code'] == 'dependency_failed'

    def test_region_mismatch_is_not_returned_as_status(self):
        events, _ = self.run_agent('Сейчас работает вход?', self.call('get_service_status', {'service_id': 'auth'}), wrong_region=True)
        result = next((value['result'] for kind, value in events if kind == 'tool' and value['name'] == 'get_service_status'))
        assert result['code'] == 'region_mismatch'

    def test_account_dependency_cannot_bypass_tool_budget(self):
        with pytest.raises(RuntimeError, match='Tool budget'):
            self.run_agent('Сейчас работает вход?', self.call('get_service_status', {'service_id': 'auth'}), tool_budget=1)
