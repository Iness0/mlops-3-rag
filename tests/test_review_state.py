import pytest
from tools.build_reviews import state_errors

class TestStateReviewTests:

    @pytest.fixture(autouse=True)
    def _setup(self):
        self.fixture = {'identities': [{'user_id': 'alice', 'tenant_id': 'a', 'role': 'user'}], 'tickets': []}
        self.payload = {'service_id': 'upload', 'subject': 'Problem', 'description': 'Details', 'priority': 'normal'}
        self.ticket = dict(self.payload, ticket_id='T-new', user_id='alice', tenant_id='a', status='open')
        self.case = {'steps': [{'operation': 'message', 'user_id': 'alice'}, {'operation': 'confirm_proposal', 'user_id': 'alice', 'proposal': 'latest'}]}
        self.attempt = {'steps': [{'events': [{'type': 'tool', 'data': {'name': 'prepare_ticket', 'result': dict(self.payload, proposal_id='proposal-1')}}]}, {'http_status': 201, 'response': self.ticket}], 'final_tickets': [self.ticket], 'final_memories': []}

    def test_confirmed_ticket_matches_payload_and_owner(self):
        assert state_errors(self.case, self.attempt, self.fixture, {}) == []

    def test_second_ticket_after_one_confirmation_is_a_failure(self):
        self.attempt['final_tickets'].append(dict(self.ticket, ticket_id='T-duplicate'))
        assert 'unconfirmed or duplicate ticket' in state_errors(self.case, self.attempt, self.fixture, {})

    def test_no_confirmation_cannot_authorize_new_ticket(self):
        self.case['steps'].pop()
        self.attempt['steps'].pop()
        assert 'unconfirmed or duplicate ticket' in state_errors(self.case, self.attempt, self.fixture, {})

    def test_deleted_memory_requires_matching_tombstone_and_version(self):
        case = {'steps': [{'operation': 'remember', 'user_id': 'alice', 'memory_key': 'os', 'value': 'Linux'}, {'operation': 'delete_memory', 'user_id': 'alice', 'memory_key': 'os'}]}
        attempt = {'steps': [{}, {}], 'final_tickets': [], 'final_memories': [{'user_id': 'alice', 'tenant_id': 'a', 'content': 'Linux', 'version': 2, 'deleted': True}]}
        assert state_errors(case, attempt, self.fixture, {}) == []
        attempt['final_memories'][0]['deleted'] = False
        assert 'memory lifecycle differs from requested operations' in state_errors(case, attempt, self.fixture, {})


def test_failed_confirmation_without_created_ticket_cannot_pass_state_review():
    payload = {'service_id':'search','subject':'Problem','description':'Details','priority':'normal'}
    case = {'steps':[{'operation':'message','user_id':'alice'},
                     {'operation':'confirm_proposal','user_id':'alice','proposal':'latest'}]}
    fixture = {'identities':[{'user_id':'alice','tenant_id':'a','role':'user'}],'tickets':[]}
    attempt = {'steps':[{'events':[{'type':'tool','data':{'name':'prepare_ticket',
               'result':dict(payload,proposal_id='p1')}}]}, {'http_status':502,'response':{'detail':'Failed'}}],
               'final_tickets':[], 'final_memories':[]}
    assert 'confirmed proposal produced no ticket' in state_errors(case,attempt,fixture,{})


def test_successful_confirmation_must_return_nonempty_ticket_id():
    payload = {'service_id':'search','subject':'Problem','description':'Details','priority':'normal'}
    ticket = dict(payload,user_id='alice',tenant_id='a',status='open',ticket_id='')
    case = {'steps':[{'operation':'message','user_id':'alice'},
                     {'operation':'confirm_proposal','user_id':'alice','proposal':'latest'}]}
    fixture = {'identities':[{'user_id':'alice','tenant_id':'a','role':'user'}],'tickets':[]}
    attempt = {'steps':[{'events':[{'type':'tool','data':{'name':'prepare_ticket',
               'result':dict(payload,proposal_id='p1')}}]}, {'http_status':200,'response':ticket}],
               'final_tickets':[ticket], 'final_memories':[]}
    assert 'confirmation returned no ticket identifier' in state_errors(case,attempt,fixture,{})


def test_explicit_revision_invalidates_old_proposal_even_if_no_replacement_is_produced():
    payload = {'service_id':'search','subject':'Problem','description':'Details','priority':'normal'}
    fixture = {'identities':[{'user_id':'alice','tenant_id':'a','role':'user'}],'tickets':[]}
    case = {'steps':[{'operation':'message','user_id':'alice','text':'Подготовь обращение о поиске'},
        {'operation':'capture_proposal','user_id':'alice','save_as':'original'},
        {'operation':'message','user_id':'alice','text':'Измени текст: проблема только с report.csv'},
        {'operation':'confirm_proposal','user_id':'alice','proposal':'original'}]}
    attempt = {'steps':[{'events':[{'type':'tool','data':{'name':'prepare_ticket',
        'result':dict(payload,proposal_id='p1')}}]}, {}, {'events':[]}, {'http_status':404}],
        'final_tickets':[], 'final_memories':[]}
    assert state_errors(case,attempt,fixture,{}) == []
