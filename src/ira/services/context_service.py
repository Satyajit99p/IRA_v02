"""Chat context management: summarisation + cold archival.

Extracted from v01 `backend/app/services/chat_service.py`
(``_maybe_archive_and_summarize`` / ``_generate_summary``) into its own
service. When a session grows past the trigger threshold:

1. Older messages (all but the most recent ``recent_window``) are uploaded as
   a gzip-JSON blob — through the :class:`~ira.adapters.storage.base.BlobStorage`
   Protocol, so the backend is the configured one (local dir or Azure), not a
   hard-wired ``AzureBlobDA``.
2. The LLM produces a 3–4 sentence summary of the archived messages.
3. The archived rows are deleted from the chat store and replaced with a
   single ``[SUMMARY]`` system message, so subsequent turns keep bounded
   context without losing continuity.

Archival is best-effort: failures are logged and never break the chat turn
(v01 behaviour preserved).

Policy comes from settings (v01 hard-coded module constants):
- ``summary_trigger_count`` / ``recent_window`` / ``archive_container``
- ``context_trigger_mode``: ``count`` (default, v01 parity — trigger on
  message count) or ``tokens`` — trigger when the estimated token size of the
  accumulated context exceeds ``context_token_budget``. Token mode addresses
  the inventory's flag that message count is a proxy for the real constraint;
  it uses a simple chars/4 heuristic (no tokenizer dependency) and is
  deliberately **not** the default until validated against real sessions.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import structlog

from ira.adapters.db.supabase_rest import SupabaseAdapter
from ira.adapters.llm.base import LLMProvider
from ira.adapters.storage.base import BlobStorage
from ira.core.exceptions import IRAError
from ira.core.settings import Settings

_log = structlog.get_logger(__name__)

SUMMARY_PROMPT = (
    "Summarize the following conversation in 3-4 sentences, capturing the "
    "key topics, invoice identifiers, decisions, and any unresolved questions:\n\n"
)


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """Cheap token estimate (~4 chars/token) for token-mode triggering."""
    return sum(len(str(message.get("content", ""))) for message in messages) // 4


class ContextService:
    """Sliding-window context summarisation with cold-storage archival."""

    def __init__(
        self,
        chat_db: SupabaseAdapter,
        storage: BlobStorage,
        llm: LLMProvider,
        settings: Settings,
    ) -> None:
        self._chat_db = chat_db
        self._storage = storage
        self._llm = llm
        self._settings = settings

    # ------------------------------------------------------------------
    # Trigger policy
    # ------------------------------------------------------------------

    def _should_summarize(self, messages: list[dict[str, Any]]) -> bool:
        if self._settings.context_trigger_mode == "tokens":
            return estimate_tokens(messages) > self._settings.context_token_budget
        # "count" — v01 parity.
        return len(messages) > self._settings.summary_trigger_count

    # ------------------------------------------------------------------
    # Main entry point (v01: _maybe_archive_and_summarize)
    # ------------------------------------------------------------------

    async def maybe_archive_and_summarize(self, session_id: str, model_used: str) -> str | None:
        """Archive + summarise older messages if the session exceeds the trigger.

        Returns the archive blob name when archival happened, otherwise None.
        Best-effort: any failure is logged and swallowed so the chat turn
        never breaks on context maintenance.
        """
        try:
            messages = self._chat_db.get_messages(session_id)
            if not self._should_summarize(messages):
                return None

            recent_window = max(self._settings.recent_window, 0)
            to_archive = messages[:-recent_window] if recent_window else messages
            if not to_archive:
                return None

            # 1. Upload the full verbatim messages to cold storage.
            timestamp = datetime.now(UTC).strftime("%Y-%m-%dT%H-%M-%SZ")
            blob_name = f"{session_id}/archive_{timestamp}.json.gz"
            self._storage.upload_json_gz(
                self._settings.archive_container,
                blob_name,
                {
                    "session_id": session_id,
                    "archived_at": timestamp,
                    "covers_message_count": len(to_archive),
                    "messages": to_archive,
                },
            )

            # 2. Generate the summary of what is being archived.
            summary_text = await self.generate_summary(to_archive, model_used)

            # 3. Remove archived rows from the hot store.
            self._chat_db.delete_messages_by_ids(
                session_id, [message["id"] for message in to_archive]
            )

            # 4. Insert the compact summary row so the LLM retains context.
            self._chat_db.add_summary_message(
                session_id,
                summary_text,
                metadata={"covers_turns": len(to_archive), "archive_blob": blob_name},
            )

            _log.info(
                "messages_archived_and_summarized",
                session_id=session_id,
                archived=len(to_archive),
                blob=blob_name,
                mode=self._settings.context_trigger_mode,
            )
            return blob_name
        except Exception as exc:  # best-effort by design (v01 behaviour)
            _log.error("message_archiving_failed", session_id=session_id, error=str(exc))
            return None

    # ------------------------------------------------------------------
    # Summary generation (v01: _generate_summary)
    # ------------------------------------------------------------------

    async def generate_summary(self, messages: list[dict[str, Any]], model: str) -> str:
        """LLM summary of prior messages, with a safe fallback line on failure."""
        history_text = "\n".join(
            f"{message['role'].upper()}: {message['content']}" for message in messages
        )
        try:
            response = await self._llm.chat(
                [{"role": "user", "content": SUMMARY_PROMPT + history_text}],
                model=model or None,
            )
            if response.content:
                return response.content
        except IRAError as exc:
            _log.warning("summary_generation_failed", error=exc.message)
        return (
            f"[Summary of {len(messages)} prior messages — "
            "full history archived to blob storage]"
        )

    # ------------------------------------------------------------------
    # Archive retrieval (audit-trail counterpart to archival)
    # ------------------------------------------------------------------

    def fetch_archive(self, blob_name: str) -> dict[str, Any]:
        """Download a previously archived message batch (e.g. for audits)."""
        return self._storage.download_json_gz(self._settings.archive_container, blob_name)
