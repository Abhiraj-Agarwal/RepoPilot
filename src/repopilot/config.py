"""All runtime settings, read from environment variables or `.env`."""

from pathlib import Path
from typing import Any, Self

from pydantic import Field, SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_HINT = "Copy .env.example to .env and fill it in, or set it as an environment variable."


class ConfigError(RuntimeError):
    """Settings are missing or invalid. Raised instead of a raw Pydantic error."""


class RetrievalSettings(BaseSettings):
    """Everything needed to build and search the index. No API key, so indexing works offline."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Small, local and free. Its 512-token input limit fits a 200-word chunk.
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    index_dir: Path = Path(".repopilot/index")
    # In words. Chunk ~200 words so one chunk holds one idea and fits the embedding model.
    chunk_size: int = Field(default=200, gt=0)
    chunk_overlap: int = Field(default=40, ge=0)
    top_k: int = Field(default=5, ge=1)

    @model_validator(mode="after")
    def _overlap_below_size(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self


class Settings(RetrievalSettings):
    # SecretStr keeps the key out of repr(), logs and tracebacks.
    gemini_api_key: SecretStr
    # An exact model ID, never an alias, so eval reports name the model that really ran.
    llm_model: str = "gemini-3.6-flash"
    llm_timeout_seconds: float = Field(default=60.0, gt=0)
    # Total tries including the first, so 1 means "no retries".
    llm_max_attempts: int = Field(default=3, ge=1, le=10)

    @field_validator("gemini_api_key")
    @classmethod
    def _not_blank(cls, value: SecretStr) -> SecretStr:
        # `GEMINI_API_KEY=` in .env gives "", which would otherwise pass and fail later as a 401.
        if not value.get_secret_value().strip():
            raise ValueError("blank")
        return value


def get_settings(**overrides: Any) -> Settings:
    """Build settings, turning validation errors into one readable ConfigError.

    Called when needed rather than at import time, so tests and tools that never call
    the real LLM work without a key.
    """
    return _load(Settings, overrides)


def get_retrieval_settings(**overrides: Any) -> RetrievalSettings:
    return _load(RetrievalSettings, overrides)


def _load[T: BaseSettings](cls: type[T], overrides: dict[str, Any]) -> T:
    try:
        return cls(**overrides)
    except ValidationError as exc:
        problems = []
        for err in exc.errors():
            name = str(err["loc"][0]).upper() if err["loc"] else "Settings"
            if err["type"] == "missing" or err["msg"].endswith("blank"):
                problems.append(f"{name} is not set.")
            else:
                problems.append(f"{name} is invalid: {err['msg']}.")
        raise ConfigError(" ".join(problems) + " " + ENV_HINT) from None
