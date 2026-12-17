import hashlib
import sys
from types import SimpleNamespace

import pytest
from sqlalchemy.exc import OperationalError

from app import health, knowledge
from app.settings import asset_hashes, prompt_path


@pytest.fixture
def pinned_embedding(tmp_path, monkeypatch):
    settings = dict(knowledge.EMBEDDING_CONFIG)
    content = b'fixed onnx fixture'
    for name in settings['files']:
        (tmp_path / name).write_bytes(content)
    settings['model_sha256'] = hashlib.sha256(content).hexdigest()
    monkeypatch.setattr(knowledge, 'EMBEDDING_CONFIG', settings)
    downloads, models = [], []
    def download(**kwargs):
        downloads.append(kwargs)
        return str(tmp_path)
    def load(**kwargs):
        models.append(kwargs)
        return 'loaded'
    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(snapshot_download=download))
    monkeypatch.setitem(sys.modules, 'huggingface_hub.errors', SimpleNamespace(LocalEntryNotFoundError=FileNotFoundError))
    monkeypatch.setitem(sys.modules, 'fastembed', SimpleNamespace(TextEmbedding=load))
    return settings, downloads, models, tmp_path


def test_embedding_uses_immutable_revision_and_verified_local_model(pinned_embedding):
    settings, downloads, models, directory = pinned_embedding
    assert knowledge.embedder() == 'loaded'
    assert downloads[0]['revision'] == settings['revision']
    assert downloads[0]['allow_patterns'] == settings['files']
    assert models[0]['specific_model_path'] == str(directory)


def test_embedding_checksum_mismatch_prevents_loading(pinned_embedding):
    settings, _, models, directory = pinned_embedding
    (directory / settings['model_file']).write_bytes(b'changed')
    with pytest.raises(ValueError, match='checksum'):
        knowledge.embedder()
    assert models == []


def test_prompt_changes_are_visible_to_release_metadata(tmp_path):
    path = tmp_path / 'system.txt'
    config = {'system_prompt_file': str(path)}
    path.write_text('original')
    previous = asset_hashes(config)
    path.write_text('changed')
    assert asset_hashes(config)['prompt_sha256'] != previous['prompt_sha256']
    assert prompt_path({'system_prompt_file': '/app/config/system-v6.txt'}).is_file()


@pytest.fixture
def infrastructure(monkeypatch):
    from contextlib import contextmanager
    from app import database
    @contextmanager
    def connect():
        yield SimpleNamespace(execute=lambda statement: SimpleNamespace(scalar_one=lambda: 'vector'))
    monkeypatch.setattr(database, 'connect', connect)
    monkeypatch.setattr(health, 'read_json', lambda *args: {})
    monkeypatch.setattr(health, 'urlopen', lambda *args, **kwargs: pytest.fail('LLM probe is forbidden'))
    monkeypatch.setenv('OPENROUTER_API_KEY', 'test-only')
    monkeypatch.setenv('OPENROUTER_MODEL', 'test:free')


def test_health_skip_llm_checks_infrastructure_only(infrastructure):
    assert health.main(['--skip-llm']) == 0


def test_health_reports_database_failure(infrastructure, monkeypatch):
    from app import database
    def unavailable():
        raise OperationalError('test', {}, RuntimeError('unavailable'))
    monkeypatch.setattr(database, 'connect', unavailable)
    assert health.main(['--skip-llm']) == 1


def test_cached_embedding_snapshot_does_not_require_network(pinned_embedding):
    _, downloads, _, _ = pinned_embedding
    knowledge.embedder()
    assert downloads[0].get('local_files_only') is True
    assert len(downloads) == 1


def test_missing_embedding_cache_downloads_only_the_pinned_revision(pinned_embedding, monkeypatch):
    settings, downloads, _, directory = pinned_embedding
    def download(**kwargs):
        downloads.append(kwargs)
        if kwargs.get('local_files_only'):
            raise FileNotFoundError('not cached')
        return str(directory)
    monkeypatch.setattr(sys.modules['huggingface_hub'], 'snapshot_download', download)
    assert knowledge.embedder() == 'loaded'
    assert len(downloads) == 2
    assert downloads[0]['local_files_only'] is True
    assert 'local_files_only' not in downloads[1]
    assert all(call['revision'] == settings['revision'] for call in downloads)
