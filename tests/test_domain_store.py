import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy import Column, MetaData, Table, Text, create_engine, insert

from domain_service.store import IdempotencyConflict, Store


@pytest.fixture
def ticket_payload():
    return {"service_id":"upload","subject":"Проблема","description":"Не загружается файл","priority":"normal"}


def test_isolation_and_region(domain_store,identities,ticket_payload):
    ticket,_ = domain_store.create_ticket(identities["alice"],"key",ticket_payload)
    assert domain_store.ticket(identities["anton"],ticket["ticket_id"]) is None
    assert domain_store.ticket(identities["boris"],ticket["ticket_id"]) is None
    assert domain_store.ticket(identities["olga"],ticket["ticket_id"]) == ticket
    assert domain_store.account(identities["alice"])["plan"] == "Team"
    assert domain_store.status(identities["alice"],"upload")["status"] == "degraded"
    assert domain_store.status(identities["boris"],"upload")["status"] == "operational"


def test_retry_concurrent_and_reseed(domain_store,identities,ticket_payload,data_dir):
    def create(_):
        return domain_store.create_ticket(identities["alice"],"request-1",ticket_payload)
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(create,range(4)))
    assert sum(created for _,created in results) == 1
    ticket = results[0][0]
    assert all(result == ticket for result,_ in results)
    domain_store.seed(data_dir / "service_state.json")
    reopened = Store(domain_store.path)
    try:
        assert reopened.ticket(identities["alice"],ticket["ticket_id"]) == ticket
        assert reopened.create_ticket(identities["alice"],"request-1",ticket_payload) == (ticket,False)
        with pytest.raises(IdempotencyConflict):
            reopened.create_ticket(identities["alice"],"request-1",dict(ticket_payload,subject="Другая проблема"))
    finally:
        reopened.close()


def test_legacy_sqlite_json_and_new_tickets_are_preserved(tmp_path,data_dir,identities,ticket_payload):
    path = tmp_path / "legacy.sqlite3"
    legacy_engine = create_engine("sqlite:///" + str(path))
    legacy = Table("tickets",MetaData(),Column("ticket_id",Text,primary_key=True),Column("user_id",Text),
                   Column("tenant_id",Text),Column("data",Text))
    ticket = dict(ticket_payload,ticket_id="T-legacy",user_id="alice",tenant_id="aurora",status="open")
    with legacy_engine.begin() as db:
        legacy.create(db)
        db.execute(insert(legacy).values(ticket_id="T-legacy",user_id="alice",tenant_id="aurora",data=json.dumps(ticket)))
    legacy_engine.dispose()
    store = Store(str(path))
    try:
        store.seed(data_dir / "service_state.json")
        assert store.ticket(identities["alice"],"T-legacy") == ticket
        assert any(row["ticket_id"] == "T-legacy" for row in store.snapshot())
    finally:
        store.close()
