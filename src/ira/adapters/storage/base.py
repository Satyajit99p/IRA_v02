"""Blob storage interface.

Both implementations (:class:`~ira.adapters.storage.azure_blob.AzureBlobStorage`,
:class:`~ira.adapters.storage.local.LocalBlobStorage`) conform to this
Protocol, making the backend swappable via ``settings.storage_backend``
(``local`` | ``azure``) — fixing v01's hard coupling to the Azure SDK.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class BlobStorage(Protocol):
    """Cold storage for gzip-compressed JSON payloads (e.g. archived chat messages)."""

    def upload_json_gz(self, container: str, blob_name: str, data: dict[str, Any]) -> str:
        """Serialise ``data`` to JSON, gzip it, and store it under
        ``container``/``blob_name``. Returns the blob name."""
        ...

    def download_json_gz(self, container: str, blob_name: str) -> dict[str, Any]:
        """Fetch and decompress a previously stored payload."""
        ...
