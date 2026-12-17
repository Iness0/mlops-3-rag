from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


class DomainResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class AccountResult(DomainResult):
    tenant_id: str
    name: str
    plan: str
    region: str
    storage_used_gib: int | float
    storage_limit_gib: int | float


class ServiceResult(DomainResult):
    service_id: str
    region: str
    status: str
    incident_id: str | None
    description: str


class TicketResult(DomainResult):
    ticket_id: str
    user_id: str
    tenant_id: str
    service_id: str
    subject: str
    description: str
    priority: str
    status: str


RESULT_SCHEMAS = {"get_account": AccountResult, "get_service_status": ServiceResult, "get_ticket": TicketResult}


class TicketInput(DomainResult):
    service_id: Literal['upload', 'auth', 'search']
    subject: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=5000)
    priority: Literal['low', 'normal', 'high'] = 'normal'


class ProposalResult(TicketInput):
    proposal_id: str
    status: Literal['awaiting_confirmation']


class SearchHit(DomainResult):
    document_id: str
    version: int
    chunk_id: int
    text: str
    source_kind: str
    scope: Literal['public', 'tenant', 'operator']
    score: float
    index_version: str
    filter_decision: Literal['allowed', 'blocked_untrusted_source']


class ToolError(DomainResult):
    error: str
    code: str | None = None
    status: int | None = None


TOOL_RESULTS = {**RESULT_SCHEMAS, 'search_knowledge': list[SearchHit],
                'prepare_ticket': ProposalResult, 'create_ticket': TicketResult}


def result_schema(name):
    return TypeAdapter(TOOL_RESULTS[name] | ToolError).json_schema()
