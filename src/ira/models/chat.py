"""Chat domain models (pydantic v2).

Successor to v01's `backend/app/models/chat.py`. Notable changes:
- `ProcessStep` is now the model (v01's `ProcessStepInfo`); the enum is
  `ProcessStepName`.
- `Citation` is a first-class model (v01 passed citation dicts through
  message metadata).
- Citation relevance is a normalised 0–100 score (v01 exposed raw L2 distance).
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class MessageRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


class ProcessStepName(StrEnum):
    """Pipeline phases surfaced to the UI as process feedback."""

    FILE_PROCESSING = "file_processing"
    QUERY_ANALYSIS = "query_analysis"
    TOOL_SELECTION = "tool_selection"
    TOOL_EXECUTION = "tool_execution"
    RETRIEVAL = "retrieval"
    RESPONSE_GENERATION = "response_generation"


class ProcessStatus(StrEnum):
    STARTING = "starting"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


class ProcessStep(BaseModel):
    """One timed pipeline phase of a chat turn (v01: ProcessStepInfo)."""

    step: ProcessStepName
    status: ProcessStatus
    started_at: datetime
    ended_at: datetime | None = None
    duration_ms: float | None = Field(
        default=None, ge=0, description="Wall-clock duration in milliseconds."
    )
    details: dict[str, Any] = Field(default_factory=dict)


class ToolCall(BaseModel):
    """A tool invocation made while answering a chat turn."""

    name: str = Field(..., min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] | list[Any] | None = None
    error: str | None = None
    duration_ms: float | None = Field(default=None, ge=0)


class Citation(BaseModel):
    """A RAG source citation attached to an assistant response."""

    model_config = ConfigDict(frozen=True)

    source: str = Field(..., min_length=1, description="Source document filename.")
    chunk_index: int = Field(..., ge=0, description="Index of the retrieved chunk.")
    text: str = Field(..., min_length=1, description="The retrieved chunk text.")
    relevance: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Normalised relevance score, 0–100 (100 = most relevant); "
        "derived from the vector-store distance — raw distances are never "
        "exposed to the API/UI.",
    )


class ChatMessage(BaseModel):
    """A persisted chat message."""

    id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    role: MessageRole
    content: str = Field(..., min_length=1, max_length=50_000)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ChatResponse(BaseModel):
    """Structured response for one chat turn (v01: MessageResponse)."""

    message: ChatMessage
    model_used: str = Field(default="", description="LLM model that produced the response.")
    tool_calls: list[ToolCall] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    process_steps: list[ProcessStep] = Field(default_factory=list)
    confidence: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Semantic-router confidence, if routed."
    )
    processing_time_ms: float | None = Field(
        default=None, ge=0, description="Total end-to-end latency in milliseconds."
    )
