import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def prompt_path(config):
    path = Path(config.get('system_prompt_file', 'config/system-v7.txt'))
    if path.is_absolute():
        if path.parts[:2] != ('/', 'app'):
            return path
        return ROOT / path.relative_to('/app')
    return ROOT / path


def asset_hashes(config):
    return {'prompt_sha256': hashlib.sha256(prompt_path(config).read_bytes()).hexdigest(),
            'embedding_config_sha256': hashlib.sha256((ROOT / 'config/embedding.toml').read_bytes()).hexdigest()}
