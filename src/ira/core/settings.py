"""Application settings.

Single source of configuration for IRA v02, loaded from environment
variables / `.env` via pydantic-settings. Replaces v01's scattered config:
`backend/app/core/config.py`, module-level constants in
`backend/app/services/chat_service.py` (SUMMARY_TRIGGER_COUNT, RECENT_WINDOW,
ARCHIVE_CONTAINER), and ad-hoc `os.getenv` calls in the agent/data layers.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal, Self

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment-based application settings.

    Field names are snake_case; matching is case-insensitive, so
    `SUMMARY_TRIGGER_COUNT=3` in `.env` populates `summary_trigger_count`.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Application ---
    app_name: str = "Invoice Reconciliation Agent"
    environment: Literal["development", "production", "test"] = "development"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: str = "http://localhost:5173"
    log_level: str = "INFO"

    # --- Database (reconciliation system of record) ---
    database_url: str = "postgresql://ira:ira@localhost:5432/ira"
    db_pool_min_size: int = 1
    db_pool_max_size: int = 10

    # --- Supabase REST (chat sessions/messages persistence) ---
    supabase_url: str = ""
    supabase_key: str = ""

    # --- Vector store ---
    vectorstore: Literal["local", "cloud"] = "local"
    chroma_persist_dir: str = ".chroma"
    chroma_api_key: str = ""
    chroma_tenant: str = ""
    chroma_database: str = ""

    # --- Blob storage ---
    storage_backend: Literal["local", "azure"] = "local"
    local_storage_dir: str = ".storage"
    azure_storage_connection_string: str = ""
    archive_container: str = "archived-chat-messages"

    # --- LLM providers ---
    ollama_host: str = "http://localhost:11434"
    ollama_timeout_seconds: int = 120
    default_model: str = "llama3.2"
    openai_api_key: str = ""
    openai_base_url: str = ""

    # --- LLM retry policy ---
    llm_max_attempts: int = 3
    llm_backoff_min_seconds: float = 1.0
    llm_backoff_max_seconds: float = 10.0

    # --- Chat context management (v01: hard-coded in chat_service.py) ---
    summary_trigger_count: int = Field(
        default=3,
        description="Summarise older messages after this many user messages in a session.",
    )
    recent_window: int = Field(
        default=1,
        description="Number of most recent messages kept verbatim when summarising.",
    )
    context_trigger_mode: Literal["count", "tokens"] = Field(
        default="count",
        description="How summarisation is triggered: 'count' (v01 parity, message "
        "count vs summary_trigger_count) or 'tokens' (estimated context tokens vs "
        "context_token_budget — available but not the default).",
    )
    context_token_budget: int = Field(
        default=2000,
        description="Estimated-token threshold used when context_trigger_mode='tokens'.",
    )
    session_timeout_hours: int = 24

    # --- Reconciliation ---
    financial_tolerance: float = Field(
        default=0.01,
        description="Relative tolerance for totals to be considered matching (1% default).",
    )

    # --- File uploads ---
    upload_dir: str = "uploads"
    max_file_size_bytes: int = 10 * 1024 * 1024  # 10 MB
    allowed_invoice_extensions: tuple[str, ...] = (".xlsx", ".xls", ".csv")
    allowed_document_extensions: tuple[str, ...] = (".pdf", ".docx", ".txt")

    # --- RAG ---
    embedding_model: str = "all-MiniLM-L6-v2"
    chunk_size: int = 80
    chunk_overlap: int = 20
    use_hybrid_search: bool = False
    rag_top_k: int = 5

    # --- Observability (optional; no-op tracing when unset) ---
    langsmith_api_key: str = ""
    langsmith_project: str = "ira-v02"

    # --- Derived helpers ---

    @property
    def is_development(self) -> bool:
        return self.environment == "development"

    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def supabase_configured(self) -> bool:
        return bool(self.supabase_url and self.supabase_key)

    @property
    def openai_configured(self) -> bool:
        return bool(self.openai_api_key)

    @property
    def langsmith_configured(self) -> bool:
        return bool(self.langsmith_api_key)

    # --- Cross-field validation (fail fast on misconfiguration) ---

    @model_validator(mode="after")
    def _validate_backend_credentials(self) -> Self:
        if self.storage_backend == "azure" and not self.azure_storage_connection_string:
            raise ValueError(
                "STORAGE_BACKEND=azure requires AZURE_STORAGE_CONNECTION_STRING to be set."
            )
        if self.vectorstore == "cloud" and not (
            self.chroma_api_key and self.chroma_tenant and self.chroma_database
        ):
            raise ValueError(
                "VECTORSTORE=cloud requires CHROMA_API_KEY, CHROMA_TENANT and "
                "CHROMA_DATABASE to be set."
            )
        return self


@lru_cache
def get_settings() -> Settings:
    """Return the cached Settings instance.

    Use as a FastAPI dependency (`Depends(get_settings)`) or call directly in
    entrypoints. Tests can bypass the cache by constructing `Settings(...)`
    with explicit values, or clear it via `get_settings.cache_clear()`.
    """
    return Settings()
