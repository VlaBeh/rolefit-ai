from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "ollama"

    llm_extraction_model: str = "qwen3.5:2b"
    llm_extraction_temperature: float = Field(default=0.0, ge=0.0, le=0.2)
    llm_extraction_reasoning_effort: str | None = "none"

    llm_rewrite_model: str = "qwen3.5:2b"
    llm_rewrite_temperature: float = Field(default=0.25, ge=0.0, le=1.0)
    llm_rewrite_reasoning_effort: str | None = "none"

    llm_timeout_seconds: float = Field(default=600.0, gt=0)

    @field_validator(
        "llm_extraction_reasoning_effort", "llm_rewrite_reasoning_effort", mode="before"
    )
    @classmethod
    def _normalize_reasoning_effort(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped or stripped.lower() == "null":
                return None
            return stripped
        return value


def get_settings() -> Settings:
    return Settings()
