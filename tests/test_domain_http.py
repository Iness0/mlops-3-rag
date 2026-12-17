import pytest


@pytest.fixture
def headers(tokens):
    return {"Authorization":"Bearer " + tokens["alice"],"Idempotency-Key":"request-1"}


@pytest.fixture
def payload():
    return {"service_id":"upload","subject":"Problem","description":"Cannot upload"}


def test_authentication_access_and_idempotency(domain_client,headers,payload,tokens):
    assert domain_client.get("/account").status_code == 401
    first = domain_client.post("/tickets",json=payload,headers=headers)
    repeated = domain_client.post("/tickets",json=payload,headers=headers)
    assert (first.status_code,repeated.status_code) == (201,200)
    assert first.json() == repeated.json()
    assert domain_client.post("/tickets",json=dict(payload,subject="Changed"),headers=headers).status_code == 409
    assert domain_client.get(f"/tickets/{first.json()['ticket_id']}",
        headers={"Authorization":"Bearer " + tokens["boris"]}).status_code == 404


@pytest.mark.parametrize('user', ['alice','boris'])
def test_post_commit_failure_then_retry_creates_one_ticket(domain_client,payload,tokens,monkeypatch,user):
    headers = {'Authorization':'Bearer '+tokens[user],'Idempotency-Key':'post-commit-retry'}
    monkeypatch.setenv("FAULT_POST_COMMIT_ERROR_ONCE","1")
    first = domain_client.post("/tickets",json=payload,headers=headers)
    second = domain_client.post("/tickets",json=payload,headers=headers)
    third = domain_client.post("/tickets",json=payload,headers=headers)
    assert (first.status_code,second.status_code,third.status_code) == (503,200,200)
    assert second.json() == third.json()
    assert second.json()['user_id'] == user
