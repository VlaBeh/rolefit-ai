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

    # qwen3.5:9b (Q4_K_M, ~6.6 GB) fits a 16 GB RAM machine with room for the OS and context.
    # Keep both steps on the same model so Ollama holds only one model in memory.
    llm_extraction_model: str = "qwen3.5:9b"
    llm_extraction_temperature: float = Field(default=0.0, ge=0.0, le=0.2)

    llm_rewrite_model: str = "qwen3.5:9b"
    llm_rewrite_temperature: float = Field(default=0.25, ge=0.0, le=1.0)

    # Local CPU inference of a 9B model can be slow; fail with a clear message instead of hanging.
    llm_timeout_seconds: float = Field(default=600.0, gt=0)


def get_settings() -> Settings:
    return Settings()
