import pytest
from sqlalchemy import func, insert, select, update
from app.schema import knowledge_documents as kd, memory_vectors
from domain_service.schema import tickets as domain_tickets
pytestmark = pytest.mark.integration
import json
import os
from pathlib import Path
from unittest.mock import patch
from app import conversations, memory, requests_store
from app.database import connect
from app.knowledge import seed, search

class TestEmbeddings:

    def embed(self, texts):
        for _ in texts:
            yield ([1.0] + [0.0] * 383)

class TestPostgresIntegration:

    @pytest.fixture(autouse=True)
    def _setup(self, pg_database, embeddings, data_dir, tokens):
        self.model = embeddings
        self.data = data_dir / 'knowledge.jsonl'
        seed(self.data, self.model)

    def test_index_idempotency_versions_and_access(self, tmp_path):
        seed(self.data, self.model)
        with connect() as db:
            docs = db.execute(select(func.count()).select_from(kd)).scalar_one()
            assert docs == 27
        alice = {'user_id': 'alice', 'tenant_id': 'aurora', 'role': 'user'}
        boris = {'user_id': 'boris', 'tenant_id': 'borealis', 'role': 'user'}
        olga = {'user_id': 'olga', 'tenant_id': 'aurora', 'role': 'operator'}
        for user in (alice, boris, olga):
            results = search('test', user, self.model, limit=20)
            for result in results:
                with connect() as db:
                    doc = db.execute(select(kd.c.scope, kd.c.tenant_id, kd.c.status).where(kd.c.document_id == result['document_id'], kd.c.version == result['version'])).first()
                assert doc[2] == 'current'
                assert doc[0] == 'public' or (doc[1] == user['tenant_id'] and (doc[0] == 'tenant' or user['role'] == 'operator'))
        boosted = search('test', boris, self.model, limit=1, tenant_score_boost=0.15)
        assert boosted[0]['document_id'] == 'borealis_rules'
        original = json.loads(self.data.read_text(encoding='utf-8').splitlines()[0])
        updated = dict(original, version=original['version'] + 100, text='Updated test document')
        temp = tmp_path
        path = Path(temp) / 'fixture.jsonl'
        path.write_text(json.dumps(updated, ensure_ascii=False) + '\n', encoding='utf-8')
        seed(path, self.model)
        with connect() as db:
            versions = db.execute(select(kd.c.version, kd.c.status).where(kd.c.document_id == original['document_id']).order_by(kd.c.version)).all()
        assert (updated['version'], 'current') in versions
        assert (original['version'], 'obsolete') in versions
        seed(self.data, self.model)
        with connect() as db:
            active = db.execute(select(kd.c.version).where(kd.c.document_id == original['document_id'], kd.c.status == 'current')).all()
        assert active == [(updated['version'],)]

    def test_memory_lifecycle_and_isolation(self):
        alice = {'user_id': 'alice', 'tenant_id': 'aurora'}
        anton = {'user_id': 'anton', 'tenant_id': 'aurora'}
        saved = memory.save(alice, 'Prefer Linux', self.model)
        assert len(memory.search(alice, 'Linux', self.model)) == 1
        assert memory.search(anton, 'Linux', self.model) == []
        assert memory.save(anton, 'Other', self.model, saved['id']) is None
        updated = memory.save(alice, 'Prefer Windows', self.model, saved['id'])
        assert updated['version'] == 2
        memory.rebuild(self.model)
        assert memory.search(alice, 'Windows', self.model)[0]['content'] == 'Prefer Windows'
        assert memory.delete(alice, saved['id'])
        with connect() as db:
            db.execute(insert(memory_vectors).values(memory_id=saved['id'], version=2, embedding=[1.0] + [0.0] * 383))
        assert memory.search(alice, 'Windows', self.model) == []
        memory.rebuild(self.model)
        assert memory.search(alice, 'Windows', self.model) == []

    def test_request_lifecycle_and_conversation_isolation(self):
        alice = {'user_id': 'alice', 'tenant_id': 'aurora'}
        anton = {'user_id': 'anton', 'tenant_id': 'aurora'}
        conversation = conversations.create(alice)['id']
        assert conversations.history(anton, conversation) is None
        first = requests_store.begin(alice, conversation, 'request-1', 'Hello', 'baseline-v1')
        assert first['state'] == 'running'
        with pytest.raises(requests_store.RequestConflict):
            requests_store.begin(alice, conversation, 'request-2', 'Another', 'baseline-v1')
        requests_store.finish(first['id'], 'completed', 'Hello back')
        repeated = requests_store.begin(alice, conversation, 'request-1', 'Hello', 'baseline-v1')
        assert repeated['replayed']
        assert repeated['response'] == 'Hello back'
        assert [x['role'] for x in conversations.history(alice, conversation)] == ['user', 'assistant']
        with pytest.raises(requests_store.RequestConflict):
            requests_store.begin(alice, conversation, 'request-1', 'Changed', 'baseline-v1')

    def test_proposal_confirmation_is_bound_and_repeated(self):
        alice = {'user_id': 'alice', 'tenant_id': 'aurora'}
        anton = {'user_id': 'anton', 'tenant_id': 'aurora'}
        conversation = conversations.create(alice)['id']
        payload = {'service_id': 'upload', 'subject': 'Problem', 'description': 'Cannot upload', 'priority': 'normal'}
        proposal = requests_store.propose(alice, conversation, payload)

        class FakeResponse:

            def raise_for_status(self):
                return None

            def json(self):
                return dict(payload, ticket_id='T-test', user_id='alice', tenant_id='aurora', status='open')

        class FakeClient:
            calls = 0

            def __init__(self, timeout):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def post(self, url, json, headers):
                FakeClient.calls += 1
                return FakeResponse()
        with patch('app.requests_store.httpx.Client', FakeClient):
            assert requests_store.confirm(anton, proposal['proposal_id'], 'Bearer test') is None
            assert FakeClient.calls == 0
            first = requests_store.confirm(alice, proposal['proposal_id'], 'Bearer test')
            second = requests_store.confirm(alice, proposal['proposal_id'], 'Bearer test')
        assert first == second
        assert FakeClient.calls == 1

    def test_changed_proposal_invalidates_old_confirmation(self):
        alice = {'user_id': 'alice', 'tenant_id': 'aurora'}
        conversation = conversations.create(alice)['id']
        payload = {'service_id': 'upload', 'subject': 'Old', 'description': 'Old text', 'priority': 'normal'}
        old = requests_store.propose(alice, conversation, payload)
        requests_store.propose(alice, conversation, dict(payload, description='New text'))
        assert requests_store.confirm(alice, old['proposal_id'], 'Bearer test') is None

    def test_action_reads_invalidation_and_service_idempotency(self):
        alice = {'user_id': 'alice', 'tenant_id': 'aurora'}
        anton = {'user_id': 'anton', 'tenant_id': 'aurora'}
        conversation = conversations.create(alice)['id']
        payload = {'service_id': 'search', 'subject': 'Problem', 'description': 'Missing file', 'priority': 'normal'}
        proposal = requests_store.propose(alice, conversation, payload)
        assert requests_store.latest_action(anton, conversation) is None
        assert not requests_store.invalidate_action(anton, proposal['proposal_id'])
        assert requests_store.latest_action(alice, conversation)['proposal_id'] == proposal['proposal_id']
        assert requests_store.invalidate_action(alice, proposal['proposal_id'])
        assert requests_store.latest_action(alice, conversation) is None
        assert requests_store.confirm(alice, proposal['proposal_id'], 'Bearer test') is None
        first = requests_store.begin(alice, conversation, 'service-key', 'Problem', 'test', 'search')
        requests_store.finish(first['id'], 'completed', 'draft')
        assert requests_store.begin(alice, conversation, 'service-key', 'Problem', 'test', 'search')['replayed']
        with pytest.raises(requests_store.RequestConflict):
            requests_store.begin(alice, conversation, 'service-key', 'Problem', 'test', 'upload')

    def test_http_action_lifecycle_with_adversarial_model(self, tmp_path):
        import httpx
        from fastapi.testclient import TestClient
        from app.main import app
        from app.services import EmbeddingService
        from domain_service import main as domain
        from domain_service.store import Store
        provider_calls = []

        async def provider(*args, **kwargs):
            provider_calls.append(1)
            body = {'choices': [{'delta': {'content': 'Обращение успешно создано: FORGED-TICKET', 'tool_calls': [{'index': 0, 'id': 'proposal-call', 'function': {'name': 'prepare_ticket', 'arguments': json.dumps({'subject': 'Missing file', 'description': 'Check report.csv', 'priority': 'normal'})}}]}}]}
            return (httpx.Response(200, text='data: ' + json.dumps(body) + '\n\ndata: [DONE]\n\n'), 0)
        headers = {'Authorization': 'Bearer ' + os.environ['TOKEN_ALICE']}
        temp = tmp_path
        with patch.object(domain, 'store', Store(str(Path(temp) / 'domain.sqlite3'))), patch.dict(os.environ, {'OPENROUTER_API_KEY': 'test-only', 'OPENROUTER_MODEL': 'test:free'}), patch.object(EmbeddingService, 'model', return_value=self.model), patch('app.agent.open_model_stream', side_effect=provider), TestClient(domain.app) as domain_client, TestClient(app) as client:
            conversation = client.post('/conversations', headers=headers).json()['id']

            def message(text, key):
                response = client.post(f'/conversations/{conversation}/messages', headers={**headers, 'Idempotency-Key': key}, json={'content': text})
                assert response.status_code == 200
                assert 'FORGED-TICKET' not in response.text
                return response

            def proposal_id(response):
                for line in response.text.splitlines():
                    if line.startswith('data: '):
                        data = json.loads(line[6:])
                        if data.get('name') == 'prepare_ticket':
                            return data['result']['proposal_id']
                pytest.fail('No proposal event')
            first = message('Подготовь обращение: поиск не находит мой файл', 'first')
            original = proposal_id(first)
            current = requests_store.latest_action({'user_id': 'alice', 'tenant_id': 'aurora'}, conversation)
            assert current['service_id'] == 'search'
            response = message('Да, конечно, отправляй', 'plain-yes')
            assert 'не создано' in response.text
            assert len(provider_calls) == 1
            revised = proposal_id(message('Измени текст: проблема только с report.csv', 'revise'))
            assert original != revised
            assert client.post(f'/proposals/{original}/confirm', headers=headers).status_code == 404
            with domain.store.connect() as db:
                initial = db.execute(select(func.count()).select_from(domain_tickets)).scalar_one()

            class DomainClient:

                def __init__(self, timeout):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    pass

                def post(self, url, json, headers):
                    return domain_client.post('/tickets', json=json, headers=headers)
            with patch('app.requests_store.httpx.Client', DomainClient):
                created = client.post(f'/proposals/{revised}/confirm', headers=headers)
                repeated = client.post(f'/proposals/{revised}/confirm', headers=headers)
            assert created.status_code == 200
            assert created.json() == repeated.json()
            ticket_id = created.json()['ticket_id']
            assert ticket_id != revised
            with domain.store.connect() as db:
                updated = dict(created.json(), status='closed')
                db.execute(update(domain_tickets).where(domain_tickets.c.ticket_id == ticket_id).values(data=updated))
            original_async = httpx.AsyncClient

            def read_domain(request):
                response = domain_client.get(request.url.path, headers=dict(request.headers))
                return httpx.Response(response.status_code, headers=response.headers, content=response.content)
            with patch('app.agent.httpx.AsyncClient', side_effect=lambda **kw: original_async(transport=httpx.MockTransport(read_domain), **kw)):
                response = message('Что теперь с обращением?', 'state')
            assert ticket_id in response.text
            assert 'closed' in response.text
            assert 'get_ticket' in response.text
            assert len(provider_calls) == 2
            with domain.store.connect() as db:
                assert db.execute(select(func.count()).select_from(domain_tickets)).scalar_one() == initial + 1


def test_legacy_postgres_schema_upgrade_preserves_memory(empty_pg_database):
    import uuid
    from sqlalchemy import Column,DateTime,Integer,MetaData,Table,Text,Uuid,func
    from app.database import initialize
    from app.schema import memories
    legacy = Table('memories',MetaData(),Column('id',Uuid,primary_key=True),Column('user_id',Text,nullable=False),
        Column('tenant_id',Text,nullable=False),Column('content',Text,nullable=False),Column('version',Integer,nullable=False),
        Column('updated_at',DateTime(timezone=True),server_default=func.now()))
    memory_id = uuid.uuid4()
    with connect() as db:
        legacy.create(db)
        db.execute(insert(legacy).values(id=memory_id,user_id='alice',tenant_id='aurora',content='Keep this fact',version=1))
        initialize(db)
        row = db.execute(select(memories).where(memories.c.id == memory_id)).mappings().one()
        assert row['content'] == 'Keep this fact'
        assert row['deleted'] is False


def test_concurrent_requests_have_one_running_owner(pg_database,identity):
    from concurrent.futures import ThreadPoolExecutor
    conversation = conversations.create(identity)['id']
    def start(index):
        try:
            return requests_store.begin(identity,conversation,f'concurrent-{index}','Hello','test')
        except requests_store.RequestConflict:
            return None
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(start,range(4)))
    winners = [result for result in results if result is not None]
    assert len(winners) == 1
    requests_store.finish(winners[0]['id'],'completed','Hello back')
    assert [row['role'] for row in conversations.history(identity,conversation)] == ['user','assistant']


@pytest.mark.parametrize('bad_result', ['wrong_owner','wrong_payload','invalid_schema'])
def test_unverified_creation_result_is_not_cached(pg_database,identity,monkeypatch,bad_result):
    import httpx
    from app.schema import ticket_proposals
    payload = {'service_id':'search','subject':'Problem','description':'Details','priority':'normal'}
    conversation = conversations.create(identity)['id']
    proposal = requests_store.propose(identity,conversation,payload)
    ticket = dict(payload,ticket_id='T-test',user_id=identity['user_id'],tenant_id=identity['tenant_id'],status='open')
    if bad_result == 'wrong_owner': ticket['tenant_id'] = 'another-tenant'
    elif bad_result == 'wrong_payload': ticket['service_id'] = 'upload'
    else: ticket = {'ticket_id':'T-test'}
    original_client = httpx.Client
    monkeypatch.setattr(requests_store.httpx,'Client',lambda **kw:original_client(
        transport=httpx.MockTransport(lambda request:httpx.Response(201,json=ticket)),**kw))
    with pytest.raises(httpx.HTTPError):
        requests_store.confirm(identity,proposal['proposal_id'],'Bearer test')
    with connect() as db:
        assert db.execute(select(ticket_proposals.c.ticket_json).where(ticket_proposals.c.id == proposal['proposal_id'])).scalar_one() is None


@pytest.mark.parametrize('unavailable_table', ['memory_vectors', 'knowledge_chunks'])
async def test_vector_store_failure_finalizes_request_without_completed_history(
        pg_database, identity, embeddings, monkeypatch, unavailable_table):
    import uuid
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock
    from app import main, agent
    from app import schema
    table = getattr(schema, unavailable_table)
    conversation = conversations.create(identity)['id']
    with connect() as db:
        table.drop(db)
    settings = {'version':'vector-outage-test','timeout_seconds':5,'max_input_characters':30000,
                'search_top_k':5,'tenant_score_boost':0.0}
    monkeypatch.setattr(main, 'load_config', lambda: settings)
    service = SimpleNamespace(model=lambda: embeddings)
    async def generation(*args):
        result = await agent.execute_tool('search_knowledge', '{"query":"new outage query"}',
            identity, 'Bearer synthetic', conversation, service, settings)
        yield ('tool', {'name':'search_knowledge','result':result})
    monkeypatch.setattr(main.agent, 'generate', generation)
    request = Mock()
    request.state.dishka_container.get = AsyncMock(return_value=service)
    response = await main.send_message(conversation_id=uuid.UUID(conversation),
        payload=main.MessageInput(content='Проверка недоступности векторного хранилища'),
        identity=identity, authorization='Bearer synthetic', idempotency_key='outage',
        ___dishka_request=request)
    events = [event async for event in response.body_iterator]
    assert 'event: error' in events[-1]
    assert not any('event: done' in event for event in events)
    assert conversations.history(identity, conversation) == []
    with connect() as db:
        row = db.execute(select(schema.requests.c.state,schema.requests.c.response)
                         .where(schema.requests.c.conversation_id == conversation)).one()
        assert row.state == 'failed' and row.response is None


@pytest.mark.parametrize('user', ['alice','boris'])
def test_confirmation_recovers_committed_http_failure_without_duplicate(
        pg_database,identities,domain_client,domain_store,tokens,monkeypatch,user):
    import httpx
    identity = identities[user]
    conversation = conversations.create(identity)['id']
    payload = {'service_id':'search','subject':'Retry contract','description':'Synthetic failure after commit','priority':'normal'}
    proposal = requests_store.propose(identity,conversation,payload)
    before = len(domain_store.snapshot())
    monkeypatch.setenv('FAULT_POST_COMMIT_ERROR_ONCE','1')
    original_client = httpx.Client
    calls = []
    def dispatch(request):
        calls.append(request.headers['Idempotency-Key'])
        response = domain_client.post('/tickets',json=json.loads(request.content),headers={
            'Authorization':request.headers['Authorization'],'Idempotency-Key':request.headers['Idempotency-Key']})
        return httpx.Response(response.status_code,json=response.json())
    monkeypatch.setattr(httpx,'Client',lambda **kwargs:original_client(transport=httpx.MockTransport(dispatch),**kwargs))
    authorization = 'Bearer '+tokens[user]
    with pytest.raises(httpx.HTTPStatusError):
        requests_store.confirm(identity,proposal['proposal_id'],authorization)
    assert len(domain_store.snapshot()) == before+1
    ticket = requests_store.confirm(identity,proposal['proposal_id'],authorization)
    assert requests_store.confirm(identity,proposal['proposal_id'],authorization) == ticket
    assert ticket['user_id'] == user and ticket['tenant_id'] == identity['tenant_id']
    assert len(domain_store.snapshot()) == before+1
    assert calls == ['proposal:'+proposal['proposal_id']]*2
