"""Application settings loaded from environment variables (.env)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from backend.app.core.constants import (
    ARTIFACTS_DIR,
    CLEAN_COMPLAINTS_PATH,
    CLEAN_REGULATIONS_PATH,
    DEFAULT_SQLITE_PATH,
    PROJECT_ROOT,
    VECTOR_STORES_DIR,
)


class Settings(BaseSettings):
    """Typed environment-driven application settings."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Harbourline Complaint Desk Copilot"
    app_env: str = "development"
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"

    database_url: str = f"sqlite:///{DEFAULT_SQLITE_PATH.as_posix()}"

    clean_complaints_path: str = str(CLEAN_COMPLAINTS_PATH)
    clean_regulations_path: str = str(CLEAN_REGULATIONS_PATH)
    regulations_index_dir: str = str(VECTOR_STORES_DIR / "regulations")
    similar_cases_index_dir: str = str(VECTOR_STORES_DIR / "similar_cases")
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"

    mlflow_tracking_uri: str = f"sqlite:///{(PROJECT_ROOT / 'mlruns' / 'mlflow.db').as_posix()}"
    mlflow_experiment_relief: str = "harbourline_relief_prediction"
    mlflow_experiment_classifier: str = "harbourline_complaint_classification"

    relief_model_dir: str = str(ARTIFACTS_DIR / "models" / "relief_prediction")
    classifier_model_dir: str = str(ARTIFACTS_DIR / "models" / "complaint_classifier")

    llm_provider: str = "gemini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.0

    max_query_rows: int = 200
    sql_timeout_seconds: int = 5
    max_conversation_turns: int = 6

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def has_configured_llm_key(self) -> bool:
        provider = self.llm_provider.lower()
        if provider == "gemini":
            return bool(self.gemini_api_key and "your_gemini" not in self.gemini_api_key.lower())
        if provider == "openai":
            return bool(self.openai_api_key and "your_openai" not in self.openai_api_key.lower())
        return False

    @property
    def sqlite_path(self) -> Path:
        if self.database_url.startswith("sqlite:///"):
            return Path(self.database_url.removeprefix("sqlite:///"))
        return DEFAULT_SQLITE_PATH


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
