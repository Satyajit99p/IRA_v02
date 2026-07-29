"""Supabase REST adapter.

Merges v01's `data/supabase_da.py` (generic insert client) and
`data/supabase_chat.py` (`SupabaseChatDB` session/message/file CRUD) into a
single client module, plus the summary-archival operations described in the
Phase 6 dev report (`add_summary_message` / `archive_messages`).

Differences from v01:
- Credentials are injected via the constructor (no ``os.getenv`` at import
  time, no module-level ``chat_db`` singleton — DI instead).
- Real-time subscription helpers (``subscribe_to_messages`` /
  ``subscribe_to_files``) are dropped with the WebSocket stack.
- Pure data access: uploading archived messages to blob storage is the
  context service's job; this adapter only reads/writes Supabase rows.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import structlog
from supabase import Client, create_client

from ira.core.exceptions import DatabaseError

_log = structlog.get_logger(__name__)

SUMMARY_PREFIX = "[SUMMARY]"


class SupabaseAdapter:
    """Supabase REST client for chat persistence and generic inserts."""

    def __init__(self, url: str, key: str) -> None:
        if not url or not key:
            raise DatabaseError("Supabase URL and key must be provided")
        try:
            self._client: Client = create_client(url, key)
        except Exception as exc:  # supabase-py raises assorted types here
            raise DatabaseError(
                "Failed to create Supabase client", detail={"error": str(exc)}
            ) from exc

    # ------------------------------------------------------------------
    # Generic insert (v01: SupabaseDB.insert)
    # ------------------------------------------------------------------

    def insert(self, table: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Insert rows into a table; returns the inserted records."""
        if not rows:
            return []
        response = self._client.table(table).insert(rows).execute()
        return response.data or []

    # ------------------------------------------------------------------
    # Session management (v01: SupabaseChatDB)
    # ------------------------------------------------------------------

    def create_session(
        self,
        model_preference: str = "llama3.2",
        expires_hours: int = 24,
        current_invoice_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create a new chat session."""
        session_data = {
            "model_preference": model_preference,
            "expires_at": (datetime.now(UTC) + timedelta(hours=expires_hours)).isoformat(),
            "current_invoice_id": current_invoice_id,
            "metadata": metadata or {},
        }
        response = self._client.table("chat_sessions").insert(session_data).execute()
        return response.data[0] if response.data else {}

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        """Get a session by ID if not expired."""
        response = (
            self._client.table("chat_sessions")
            .select("*")
            .eq("id", session_id)
            .gt("expires_at", datetime.now(UTC).isoformat())
            .execute()
        )
        return response.data[0] if response.data else None

    def update_session(self, session_id: str, **fields: Any) -> dict[str, Any]:
        """Update session properties."""
        response = (
            self._client.table("chat_sessions").update(fields).eq("id", session_id).execute()
        )
        return response.data[0] if response.data else {}

    def extend_session(self, session_id: str, extend_hours: int = 24) -> bool:
        """Extend session expiration time."""
        new_expiry = (datetime.now(UTC) + timedelta(hours=extend_hours)).isoformat()
        response = (
            self._client.table("chat_sessions")
            .update({"expires_at": new_expiry})
            .eq("id", session_id)
            .execute()
        )
        return bool(response.data)

    def cleanup_expired_sessions(self) -> int:
        """Delete expired sessions (cascades to messages and files)."""
        response = self._client.rpc("cleanup_expired_sessions").execute()
        return response.data or 0

    def list_active_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        """List non-expired sessions, most recent first."""
        response = (
            self._client.table("chat_sessions")
            .select("id, created_at, expires_at, model_preference, current_invoice_id")
            .gt("expires_at", datetime.now(UTC).isoformat())
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
        )
        return response.data or []

    # ------------------------------------------------------------------
    # Message management
    # ------------------------------------------------------------------

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append a message to a session."""
        message_data = {
            "session_id": session_id,
            "role": role,
            "content": content,
            "metadata": metadata or {},
        }
        response = self._client.table("chat_messages").insert(message_data).execute()
        return response.data[0] if response.data else {}

    def get_messages(
        self, session_id: str, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        """Messages for a session ordered by creation time."""
        response = (
            self._client.table("chat_messages")
            .select("*")
            .eq("session_id", session_id)
            .order("created_at")
            .range(offset, offset + limit - 1)
            .execute()
        )
        return response.data or []

    def get_conversation_history(
        self, session_id: str, include_metadata: bool = False
    ) -> list[dict[str, Any]]:
        """Conversation history shaped for LLM consumption (role/content pairs)."""
        formatted: list[dict[str, Any]] = []
        for msg in self.get_messages(session_id):
            entry: dict[str, Any] = {"role": msg["role"], "content": msg["content"]}
            if include_metadata and msg.get("metadata"):
                entry["metadata"] = msg["metadata"]
            formatted.append(entry)
        return formatted

    def delete_messages(self, session_id: str) -> None:
        """Delete all messages for a session."""
        self._client.table("chat_messages").delete().eq("session_id", session_id).execute()

    def delete_messages_by_ids(self, session_id: str, message_ids: list[str]) -> None:
        """Delete specific messages by UUID (used during summary archiving)."""
        if not message_ids:
            return
        (
            self._client.table("chat_messages")
            .delete()
            .eq("session_id", session_id)
            .in_("id", message_ids)
            .execute()
        )

    # ------------------------------------------------------------------
    # Context summarisation support (Phase 6 behaviour)
    # ------------------------------------------------------------------

    def add_summary_message(
        self,
        session_id: str,
        summary: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Insert an LLM-generated summary as a ``[SUMMARY]``-prefixed system message.

        The summary replaces older messages in the LLM context after those
        messages have been archived to cold storage by the context service.
        """
        meta = {"is_summary": True, **(metadata or {})}
        return self.add_message(
            session_id, role="system", content=f"{SUMMARY_PREFIX} {summary}", metadata=meta
        )

    def archive_messages(
        self, session_id: str, message_ids: list[str]
    ) -> list[dict[str, Any]]:
        """Remove messages that have been archived externally; returns the removed rows.

        The caller (context service) is responsible for having uploaded the
        full message objects to blob storage *before* calling this. This
        method fetches the rows (for verification/return) and deletes them.
        """
        if not message_ids:
            return []
        response = (
            self._client.table("chat_messages")
            .select("*")
            .eq("session_id", session_id)
            .in_("id", message_ids)
            .execute()
        )
        archived = response.data or []
        self.delete_messages_by_ids(session_id, message_ids)
        _log.info(
            "messages_archived", session_id=session_id, count=len(archived)
        )
        return archived

    # ------------------------------------------------------------------
    # Session file records
    # ------------------------------------------------------------------

    def add_session_file(
        self,
        session_id: str,
        filename: str,
        file_path: str,
        file_size: int,
        mime_type: str,
    ) -> dict[str, Any]:
        """Record an uploaded file for a session."""
        file_data = {
            "session_id": session_id,
            "filename": filename,
            "file_path": file_path,
            "file_size": file_size,
            "mime_type": mime_type,
            "processing_status": "pending",
        }
        response = self._client.table("session_files").insert(file_data).execute()
        return response.data[0] if response.data else {}

    def update_file_status(self, file_id: str, status: str) -> bool:
        """Update a file's processing status."""
        response = (
            self._client.table("session_files")
            .update({"processing_status": status})
            .eq("id", file_id)
            .execute()
        )
        return bool(response.data)

    def get_session_files(self, session_id: str) -> list[dict[str, Any]]:
        """All file records for a session, newest first."""
        response = (
            self._client.table("session_files")
            .select("*")
            .eq("session_id", session_id)
            .order("uploaded_at", desc=True)
            .execute()
        )
        return response.data or []

    def get_file_by_path(self, file_path: str) -> dict[str, Any] | None:
        """File record matching a stored path."""
        response = (
            self._client.table("session_files").select("*").eq("file_path", file_path).execute()
        )
        return response.data[0] if response.data else None

    def delete_session_files(self, session_id: str) -> None:
        """Delete all file records for a session."""
        self._client.table("session_files").delete().eq("session_id", session_id).execute()

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def get_session_stats(self, session_id: str) -> dict[str, Any]:
        """Aggregate statistics for a session."""
        session = self.get_session(session_id)
        if not session:
            return {}
        messages = self.get_messages(session_id)
        files = self.get_session_files(session_id)
        return {
            "session_id": session_id,
            "created_at": session["created_at"],
            "expires_at": session["expires_at"],
            "model_preference": session["model_preference"],
            "message_count": len(messages),
            "file_count": len(files),
            "user_messages": len([m for m in messages if m["role"] == "user"]),
            "assistant_messages": len([m for m in messages if m["role"] == "assistant"]),
            "current_invoice_id": session.get("current_invoice_id"),
        }
