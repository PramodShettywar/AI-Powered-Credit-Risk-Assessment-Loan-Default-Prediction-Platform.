"""Runtime settings, read from environment variables or a local .env file."""
from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

from .paths import ROOT  # importing paths also loads .env


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CREDITWISE_", extra="ignore")

    database_url: str = f"sqlite:///{ROOT / 'runtime' / 'creditwise.db'}"
    cors_origins: str = "http://localhost:5173"
    # The assistant uses an LLM only when both the key and the model are set
    llm_model: str = ""
    llm_effort: str = "low"
    llm_max_iterations: int = 6


@lru_cache
def get_settings() -> Settings:
    return Settings()
