"""Конфігурація застосунку з розділенням параметрів для Extraction та Rewriting."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "ollama"

    llm_extraction_model: str = "qwen3:8b"
    llm_extraction_temperature: float = Field(default=0.0, ge=0.0, le=0.2)

    llm_rewrite_model: str = "qwen3:8b"
    llm_rewrite_temperature: float = Field(default=0.25, ge=0.0, le=1.0)

    database_path: str = "data/rolefit.sqlite3"


def get_settings() -> Settings:
    return Settings()
