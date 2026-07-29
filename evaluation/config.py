"""Evaluation framework configuration.

Port of v01 `evaluation/config.py`, aligned with the v02 settings names
(DATABASE_URL instead of the five SUPABASE_DB_* variables).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

EVALUATION_ROOT = Path(__file__).resolve().parent


@dataclass
class EvaluationConfig:
    """Configuration for the evaluation framework (env-based with defaults)."""

    # LangSmith
    langsmith_api_key: str = field(
        default_factory=lambda: os.getenv("LANGSMITH_API_KEY", "")
    )
    langsmith_project: str = field(
        default_factory=lambda: os.getenv("LANGSMITH_PROJECT", "invoice-reconciliation-eval")
    )
    langsmith_endpoint: str = field(
        default_factory=lambda: os.getenv(
            "LANGSMITH_ENDPOINT", "https://api.smith.langchain.com"
        )
    )
    langsmith_tracing: bool = field(
        default_factory=lambda: os.getenv("LANGSMITH_TRACING", "true").lower() == "true"
    )

    # Database (v02: single DSN)
    database_url: str = field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL", "postgresql://ira:ira@localhost:5432/ira"
        )
    )

    # Paths
    test_data_path: Path = EVALUATION_ROOT / "data" / "test_cases"
    reports_path: Path = EVALUATION_ROOT / "reports"

    # Batch / model
    batch_size: int = 10
    llm_model: str = field(default_factory=lambda: os.getenv("DEFAULT_MODEL", "llama3.2"))
    ollama_host: str = field(
        default_factory=lambda: os.getenv("OLLAMA_HOST", "http://localhost:11434")
    )
    judge_model: str = field(
        default_factory=lambda: os.getenv("EVAL_JUDGE_MODEL", "llama3.2")
    )

    # RAG
    chroma_collection_name: str = "invoice_reconciliation_rules"

    def validate(self) -> bool:
        """Check the minimum configuration needed to run evaluations."""
        if not self.database_url:
            print("Missing DATABASE_URL")
            return False
        if self.langsmith_tracing and not self.langsmith_api_key:
            print("Warning: LangSmith tracing enabled but LANGSMITH_API_KEY not set")
        return True


# Module-level instance (evaluation scripts are short-lived CLIs; a shared
# instance is fine here, unlike in the long-running application).
config = EvaluationConfig()
