"""Azure Blob Storage implementation of the BlobStorage Protocol.

Ported from v01 `data/azure_blob_da.py`, with the connection string injected
via the constructor (v01 read ``os.environ`` directly) and SDK errors
translated to :class:`~ira.core.exceptions.StorageError`.
"""

from __future__ import annotations

from typing import Any

import structlog
from azure.core.exceptions import AzureError
from azure.storage.blob import BlobServiceClient, ContentSettings

from ira.adapters.storage.base import from_json_gz, to_json_gz
from ira.core.exceptions import StorageError

_log = structlog.get_logger(__name__)


class AzureBlobStorage:
    """Gzip-JSON archival on Azure Blob Storage (v01: AzureBlobDA)."""

    def __init__(self, connection_string: str) -> None:
        if not connection_string:
            raise StorageError("Azure storage connection string must be provided")
        try:
            self._client = BlobServiceClient.from_connection_string(connection_string)
        except (AzureError, ValueError) as exc:
            raise StorageError(
                "Failed to create Azure Blob client", detail={"error": str(exc)}
            ) from exc

    def upload_json_gz(self, container: str, blob_name: str, data: dict[str, Any]) -> str:
        """Compress ``data`` as gzip+JSON and upload. Returns the blob name."""
        compressed = to_json_gz(data)
        try:
            blob = self._client.get_blob_client(container=container, blob=blob_name)
            blob.upload_blob(
                compressed,
                overwrite=True,
                content_settings=ContentSettings(content_type="application/gzip"),
            )
        except AzureError as exc:
            raise StorageError(
                "Blob upload failed",
                detail={"container": container, "blob_name": blob_name, "error": str(exc)},
            ) from exc
        _log.info(
            "blob_uploaded",
            backend="azure",
            container=container,
            blob_name=blob_name,
            bytes=len(compressed),
        )
        return blob_name

    def download_json_gz(self, container: str, blob_name: str) -> dict[str, Any]:
        """Download and decompress a gzip+JSON blob."""
        try:
            blob = self._client.get_blob_client(container=container, blob=blob_name)
            raw = blob.download_blob().readall()
        except AzureError as exc:
            raise StorageError(
                "Blob download failed",
                detail={"container": container, "blob_name": blob_name, "error": str(exc)},
            ) from exc
        return from_json_gz(raw)
