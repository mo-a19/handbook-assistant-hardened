"""All settings, read from the environment or from .env.local."""

from pathlib import Path
from typing import Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env.local", extra="ignore", env_ignore_empty=True, hide_input_in_errors=True
    )

    # Only the server knows these. A visitor can never choose where the key is sent.
    model_base_url: str = Field(pattern=r"^https?://")
    model_api_key: SecretStr
    chat_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"

    admin_password: SecretStr = Field(min_length=16)
    reader_password: SecretStr = Field(min_length=16)

    database: Path = Path("data/handbook.db")
    questions_per_minute: int = Field(default=20, ge=1)
    max_file_bytes: int = 2 * 1024 * 1024
    max_files: int = 10
    top_k: int = 4

    @model_validator(mode="after")
    def passwords_differ(self) -> Self:
        if self.admin_password.get_secret_value() == self.reader_password.get_secret_value():
            raise ValueError("ADMIN_PASSWORD and READER_PASSWORD must be different")
        return self
