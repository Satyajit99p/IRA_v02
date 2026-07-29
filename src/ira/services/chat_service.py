"""Chat service: session management, routing, tool-calling loop, timing.

Successor to the orchestration portion of v01
`backend/app/services/chat_service.py` (`EnhancedChatService`). Key changes:

- **No WebSocket coupling.** The v01 constructor required a
  ``ConnectionManager`` and broadcast every step over a channel the frontend
  stopped listening to in Phase 2. v02 returns all process steps inline in
  the response object — matching v01's actual behaviour, minus the zombie
  transport.
- The tool-calling loop lives here, driven by the injected
  :class:`~ira.adapters.llm.base.LLMProvider` and the derived registry/schemas
  from ``agent/tools.py`` (v01 delegated to ``chat_agent.process_user_intent``
  in a thread with a contextvar hand-off; v02 is natively async).
- ``use_hybrid_search`` is passed as an explicit tool argument (v01 set a
  ContextVar and copied contexts across threads).
- Routing uses the injected lazy :class:`~ira.agent.router.ToolRouter`; when a
  tool is confidently predicted, only that tool's schema is sent to the LLM
  (v01's token-saving behaviour).
- RAG citations: when the turn used ``suggest_business_rules``, citations are
  attached to the response as typed models with 0–100 relevance.
- Returns a typed :class:`~ira.models.chat.ChatResponse`.
"""

from __future__ import annotations

import inspect
import time
from datetime import UTC, datetime
from typing import Any

import structlog

from ira.adapters.db.supabase_rest import SupabaseAdapter
from ira.adapters.llm.base import LLMProvider
from ira.agent.router import ToolRouter
from ira.agent.tools import ReconciliationTools, tool_registry, tool_schemas
from ira.core.exceptions import SessionNotFoundError
from ira.core.settings import Settings
from ira.models.chat import (
    ChatMessage,
    ChatResponse,
    Citation,
    MessageRole,
    ProcessStatus,
    ProcessStep,
    ProcessStepName,
    ToolCall,
)
from ira.services.context_service import ContextService
from ira.services.rag_service import RagService

_log = structlog.get_logger(__name__)

MAX_TOOL_ITERATIONS = 5
ERROR_RESPONSE = "I'm experiencing technical difficulties. Please try again in a moment."


class ChatService:
    """Process chat turns: route → tool loop → persist → summarise → respond."""

    def __init__(
        self,
        chat_db: SupabaseAdapter,
        tools: ReconciliationTools,
        llm: LLMProvider,
        context: ContextService,
        settings: Settings,
        *,
        router: ToolRouter | None = None,
        rag: RagService | None = None,
    ) -> None:
        self._chat_db = chat_db
        self._tools = tools
        self._registry = tool_registry(tools)
        self._schemas = tool_schemas(tools)
        self._llm = llm
        self._context = context
        self._settings = settings
        self._router = router
        self._rag = rag

    # ------------------------------------------------------------------
    # Main entry point (v01: process_message)
    # ------------------------------------------------------------------

    async def process_message(
        self,
        session_id: str,
        user_message: str,
        *,
        metadata: dict[str, Any] | None = None,
        use_hybrid_search: bool = False,
    ) -> ChatResponse:
        """Process one user turn and return the structured response.

        Raises SessionNotFoundError for unknown/expired sessions; all other
        failures degrade to a stored, user-friendly error response (v01
        behaviour).
        """
        start = time.monotonic()
        process_steps: list[ProcessStep] = []

        session = self._chat_db.get_session(session_id)
        if not session:
            raise SessionNotFoundError(
                f"Session {session_id} not found or expired",
                detail={"session_id": session_id},
            )
        model_used = session.get("model_preference") or self._settings.default_model

        try:
            # Step 1: Query analysis (semantic routing)
            routed_tool, confidence, analysis_step = self._analyze_query(user_message)
            process_steps.append(analysis_step)

            # Step 2: Tool-calling loop
            history = self._chat_db.get_conversation_history(session_id)
            step_start = time.monotonic()
            started_at = datetime.now(UTC)
            content, tool_calls = await self._run_tool_loop(
                user_message,
                history,
                model=model_used,
                routed_tool=routed_tool,
                use_hybrid_search=use_hybrid_search,
            )
            process_steps.append(
                self._completed_step(
                    ProcessStepName.TOOL_EXECUTION,
                    started_at,
                    step_start,
                    {"tools_executed": len(tool_calls)},
                )
            )

            # v01 fallback: router predicted a tool the LLM never called.
            if routed_tool and not any(call.name == routed_tool for call in tool_calls):
                tool_calls.append(
                    ToolCall(name=routed_tool, arguments={}, result={"inferred": True})
                )

            # Step 3: Citations for rule-based answers
            citations = self._citations_for(tool_calls, user_message, use_hybrid_search)

            process_steps.append(
                self._completed_step(
                    ProcessStepName.RESPONSE_GENERATION,
                    datetime.now(UTC),
                    time.monotonic(),
                    {},
                )
            )

            # Persist both sides of the turn.
            self._chat_db.add_message(session_id, "user", user_message, metadata or {})
            processing_time_ms = (time.monotonic() - start) * 1000
            assistant_metadata = {
                "tool_calls": [call.model_dump(mode="json") for call in tool_calls],
                "citations": [citation.model_dump(mode="json") for citation in citations],
                "model_used": model_used,
                "processing_time_ms": processing_time_ms,
                "confidence": confidence,
                "process_steps": [step.model_dump(mode="json") for step in process_steps],
            }
            stored = self._chat_db.add_message(
                session_id, "assistant", content, assistant_metadata
            )

            # Context maintenance (best-effort inside the service).
            await self._context.maybe_archive_and_summarize(session_id, model_used)

            return ChatResponse(
                message=self._stored_message(stored, session_id, content),
                model_used=model_used,
                tool_calls=tool_calls,
                citations=citations,
                process_steps=process_steps,
                confidence=confidence,
                processing_time_ms=processing_time_ms,
            )

        except SessionNotFoundError:
            raise
        except Exception as exc:
            _log.error("chat_turn_failed", session_id=session_id, error=str(exc), exc_info=True)
            return self._error_response(
                session_id, user_message, metadata, model_used, exc, start
            )

    # ------------------------------------------------------------------
    # Step 1: routing (v01: semantic matcher block)
    # ------------------------------------------------------------------

    def _analyze_query(self, user_message: str) -> tuple[str | None, float | None, ProcessStep]:
        step_start = time.monotonic()
        started_at = datetime.now(UTC)
        routed_tool: str | None = None
        confidence: float | None = None
        details: dict[str, Any] = {}

        if self._router is not None:
            try:
                prediction = self._router.predict(user_message)
                routed_tool = prediction.get("predicted_class")
                confidence = prediction.get("confidence")
                details = {"tool_prediction": routed_tool, "confidence": confidence}
            except Exception as exc:  # routing is an optimisation, never fatal
                _log.warning("semantic_routing_failed", error=str(exc))
                details = {"error": "Semantic matching unavailable"}
        else:
            details = {"note": "Using all available tools"}

        return routed_tool, confidence, self._completed_step(
            ProcessStepName.QUERY_ANALYSIS, started_at, step_start, details
        )

    # ------------------------------------------------------------------
    # Step 2: tool-calling loop (v01: chat_agent.process_user_intent)
    # ------------------------------------------------------------------

    async def _run_tool_loop(
        self,
        user_message: str,
        history: list[dict[str, Any]],
        *,
        model: str,
        routed_tool: str | None,
        use_hybrid_search: bool,
    ) -> tuple[str, list[ToolCall]]:
        """Multi-turn LLM tool-calling until the model answers in text."""
        # Token saving (v01 behaviour): send only the routed tool's schema
        # when routing succeeded, otherwise every schema.
        schemas = (
            [s for s in self._schemas if s["function"]["name"] == routed_tool]
            if routed_tool
            else self._schemas
        ) or self._schemas

        messages: list[dict[str, Any]] = [*history, {"role": "user", "content": user_message}]
        tool_calls: list[ToolCall] = []

        for _ in range(MAX_TOOL_ITERATIONS):
            response = await self._llm.chat(messages, model=model, tools=schemas)
            if not response.has_tool_calls:
                return response.content or "", tool_calls

            for requested in response.tool_calls:
                call_start = time.monotonic()
                result, error = await self._execute_tool(
                    requested.name, requested.arguments, use_hybrid_search
                )
                duration_ms = (time.monotonic() - call_start) * 1000
                tool_calls.append(
                    ToolCall(
                        name=requested.name,
                        arguments=requested.arguments,
                        result=result,
                        error=error,
                        duration_ms=duration_ms,
                    )
                )
                messages.append(
                    {
                        "role": "tool",
                        "name": requested.name,
                        "content": str(error) if error else str(result),
                    }
                )

        # Iteration cap reached: ask for a final text answer without tools.
        response = await self._llm.chat(messages, model=model)
        return response.content or "", tool_calls

    async def _execute_tool(
        self, name: str, arguments: dict[str, Any], use_hybrid_search: bool
    ) -> tuple[Any, str | None]:
        """Execute one registered tool (sync or async); errors become data."""
        func = self._registry.get(name)
        if func is None:
            return None, f"Unknown tool: {name}"
        # Explicit argument replaces v01's cross-thread ContextVar toggle.
        if name == "suggest_business_rules":
            arguments = {**arguments, "use_hybrid_search": use_hybrid_search}
        try:
            result = func(**arguments)
            if inspect.isawaitable(result):
                result = await result
            return result, None
        except Exception as exc:
            _log.warning("tool_execution_failed", tool=name, error=str(exc))
            return None, str(exc)

    # ------------------------------------------------------------------
    # Step 3: citations (Phase-5 feature, typed)
    # ------------------------------------------------------------------

    def _citations_for(
        self, tool_calls: list[ToolCall], user_message: str, use_hybrid_search: bool
    ) -> list[Citation]:
        if self._rag is None:
            return []
        if not any(call.name == "suggest_business_rules" for call in tool_calls):
            return []
        try:
            return self._rag.retrieve(
                user_message, n_results=self._settings.rag_top_k, hybrid=use_hybrid_search
            )
        except Exception as exc:  # citations enrich, never break
            _log.warning("citation_retrieval_failed", error=str(exc))
            return []

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _completed_step(
        step: ProcessStepName,
        started_at: datetime,
        monotonic_start: float,
        details: dict[str, Any],
    ) -> ProcessStep:
        return ProcessStep(
            step=step,
            status=ProcessStatus.COMPLETED,
            started_at=started_at,
            ended_at=datetime.now(UTC),
            duration_ms=(time.monotonic() - monotonic_start) * 1000,
            details=details,
        )

    @staticmethod
    def _stored_message(
        stored: dict[str, Any], session_id: str, content: str
    ) -> ChatMessage:
        return ChatMessage(
            id=str(stored.get("id", "unsaved")),
            session_id=session_id,
            role=MessageRole.ASSISTANT,
            content=content or " ",
            metadata=stored.get("metadata", {}),
        )

    def _error_response(
        self,
        session_id: str,
        user_message: str,
        metadata: dict[str, Any] | None,
        model_used: str,
        exc: Exception,
        start: float,
    ) -> ChatResponse:
        """Store and return the friendly degraded response (v01 behaviour)."""
        processing_time_ms = (time.monotonic() - start) * 1000
        error_metadata = {"error": str(exc), "processing_time_ms": processing_time_ms}
        try:
            self._chat_db.add_message(session_id, "user", user_message, metadata or {})
            stored = self._chat_db.add_message(
                session_id, "assistant", ERROR_RESPONSE, error_metadata
            )
        except Exception as db_exc:
            _log.error("error_persistence_failed", error=str(db_exc))
            stored = {}
        return ChatResponse(
            message=self._stored_message(stored, session_id, ERROR_RESPONSE),
            model_used=model_used,
            processing_time_ms=processing_time_ms,
        )
