"""Runtime settings. Values come from CATALOG_* environment variables, never from Git."""

from pathlib import Path
from typing import Literal, Self

from pydantic import Field, PostgresDsn, SecretStr, TypeAdapter, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CATALOG_", frozen=True, hide_input_in_errors=True)

    environment: Literal["local", "test", "cloud"] = "local"
    data_dir: Path = Path("data")
    artifact_dir: Path = Path("artifacts")
    # SecretStr keeps the password out of logs and error messages.
    database_url: SecretStr | None = None
    gcp_project: str | None = None
    gcp_region: str | None = None
    max_image_bytes: int = Field(default=1_000_000, gt=0, le=10_000_000)
    max_image_pixels: int = Field(default=20_000_000, gt=0, le=50_000_000)

    max_text_chars: int = Field(default=500, gt=0, le=5_000)
    model_device: Literal["cpu", "mps"] | None = None  # None selects the best local device
    model_threads: int | None = Field(default=None, gt=0, le=64)  # for exported models
    model_timeout_seconds: float = Field(default=5.0, gt=0, le=60)
    max_batch: int = Field(default=8, gt=0, le=64)  # searches that the model embeds together
    queue_timeout_seconds: float = Field(default=2.0, gt=0, le=60)
    refresh_seconds: float = Field(default=5.0, gt=0, le=3600)
    trace_console: bool = False
    telemetry_export: bool = False  # send traces and metrics to Google Cloud
    images_dir: Path | None = None  # product photos for the demo page

    @model_validator(mode="after")
    def check_environment(self) -> Self:
        if self.database_url is not None:
            try:
                TypeAdapter(PostgresDsn).validate_python(self.database_url.get_secret_value())
            except ValueError:
                raise ValueError("database_url must be a PostgreSQL URL") from None
        if self.environment == "cloud":
            missing = [n for n in ("database_url", "gcp_project") if getattr(self, n) is None]
            if missing:
                raise ValueError(f"cloud environment requires: {', '.join(missing)}")
        if self.telemetry_export and not (self.gcp_project and self.gcp_region):
            raise ValueError("telemetry_export requires gcp_project and gcp_region")
        return self
