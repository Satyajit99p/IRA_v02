"""Blob storage interface.

Both implementations (:class:`~ira.adapters.storage.azure_blob.AzureBlobStorage`,
:class:`~ira.adapters.storage.local.LocalBlobStorage`) conform to this
Protocol, making the backend swappable via ``settings.storage_backend``
(``local`` | ``azure``) — fixing v01's hard coupling to the Azure SDK.
"""

from __future__ import annotations

import gzip
import json
from typing import Any, Protocol, runtime_checkable


def to_json_gz(data: dict[str, Any]) -> bytes:
    """Serialise to JSON and gzip-compress (shared by all backends)."""
    return gzip.compress(json.dumps(data, default=str).encode("utf-8"))


def from_json_gz(raw: bytes) -> dict[str, Any]:
    """Decompress and deserialise a gzip-JSON payload."""
    return json.loads(gzip.decompress(raw).decode("utf-8"))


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
