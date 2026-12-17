import json
import urllib.request
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]


def pytest_addoption(parser):
    parser.addoption("--run-integration",action="store_true",default=False,help="Create isolated PostgreSQL databases")


@pytest.fixture
def data_dir():
    return ROOT / "data"


@pytest.fixture
def tokens(monkeypatch, data_dir):
    monkeypatch.setenv("DOMAIN_FIXTURE",str(data_dir / "service_state.json"))
    result = {user:f"test-token-{user}" for user in ("alice","anton","olga","boris")}
    for user,token in result.items(): monkeypatch.setenv("TOKEN_"+user.upper(),token)
    return result


@pytest.fixture
def identities(data_dir):
    return {row["user_id"]:row for row in json.loads((data_dir / "service_state.json").read_text())["identities"]}


@pytest.fixture
def identity(identities):
    return identities["alice"]


class FixedEmbeddings:
    def embed(self,texts):
        for _ in texts:
            yield [1.0] + [0.0] * 383


@pytest.fixture
def embeddings():
    return FixedEmbeddings()


@pytest.fixture
def domain_store(tmp_path,data_dir):
    from domain_service.store import Store
    store = Store(str(tmp_path / "domain.sqlite3"))
    store.seed(data_dir / "service_state.json")
    yield store
    store.close()


@pytest.fixture
def domain_client(domain_store,tokens,monkeypatch):
    from fastapi.testclient import TestClient
    from domain_service import main
    monkeypatch.setattr(main,"store",domain_store)
    with TestClient(main.app) as client:
        yield client


@pytest.fixture(autouse=True)
def no_external_llm(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY",raising=False)
    original_urlopen = urllib.request.urlopen
    def urlopen(request, *args, **kwargs):
        url = request if isinstance(request, str) else request.full_url
        if httpx.URL(url).host == 'openrouter.ai':
            pytest.fail('Tests must never access the external LLM')
        return original_urlopen(request, *args, **kwargs)
    monkeypatch.setattr(urllib.request, 'urlopen', urlopen)
    original_async = httpx.AsyncHTTPTransport.handle_async_request
    original_sync = httpx.HTTPTransport.handle_request
    async def async_request(transport,request):
        if request.url.host == "openrouter.ai":
            pytest.fail("Tests must never access the external LLM")
        return await original_async(transport,request)
    def sync_request(transport,request):
        if request.url.host == "openrouter.ai":
            pytest.fail("Tests must never access the external LLM")
        return original_sync(transport,request)
    monkeypatch.setattr(httpx.AsyncHTTPTransport,"handle_async_request",async_request)
    monkeypatch.setattr(httpx.HTTPTransport,"handle_request",sync_request)


@pytest.fixture
def empty_pg_database(request,monkeypatch):
    if not request.config.getoption("--run-integration"):
        pytest.skip("Use --run-integration for isolated PostgreSQL tests")
    from app.evaluation import create_database,db_name,drop_database
    name = db_name()
    create_database(name)
    monkeypatch.setenv("PGDATABASE",name)
    try:
        yield name
    finally:
        drop_database(name)


@pytest.fixture
def pg_database(empty_pg_database):
    from app.database import connect,initialize
    with connect() as db:
        initialize(db)
    return empty_pg_database
