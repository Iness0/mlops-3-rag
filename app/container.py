import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from dishka import Provider, Scope, provide

from app.services import EmbeddingService

@dataclass(frozen=True)
class Settings:
    openrouter_model: str
    openrouter_api_key: str


class ApplicationProvider(Provider):
    embeddings = provide(EmbeddingService, scope=Scope.APP)

    @provide(scope=Scope.APP)
    def settings(self) -> Settings:
        config_path = Path(os.getenv("AGENT_CONFIG", "/app/config/baseline.toml"))
        config = tomllib.loads(config_path.read_text()) if config_path.exists() else {}
        return Settings(
            openrouter_model=os.getenv("OPENROUTER_MODEL") or config.get("model", ""),
            openrouter_api_key=os.getenv("OPENROUTER_API_KEY", ""),
        )
