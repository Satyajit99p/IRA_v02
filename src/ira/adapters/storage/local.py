"""Local-disk implementation of the BlobStorage Protocol.

New in v02 (no v01 equivalent): enables fully offline development and tests
without Azure credentials. Containers map to sub-directories and blobs to
``.json.gz`` files under a configured root directory
(``settings.local_storage_dir``).
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import structlog

from ira.core.exceptions import StorageError

_log = structlog.get_logger(__name__)


class LocalBlobStorage:
    """Gzip-JSON archival on the local filesystem (dev/test backend)."""

    def __init__(self, root_dir: str) -> None:
        if not root_dir:
            raise StorageError("Local storage root directory must be provided")
        self._root = Path(root_dir)
        try:
            self._root.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise StorageError(
                "Failed to create local storage root",
                detail={"root_dir": root_dir, "error": str(exc)},
            ) from exc

    def _blob_path(self, container: str, blob_name: str) -> Path:
        """Resolve a blob to a path strictly inside the storage root.

        Blob names may contain ``/`` separators (e.g. ``{session_id}/{ts}.json.gz``);
        path traversal outside the root is rejected.
        """
        path = (self._root / container / blob_name).resolve()
        root = self._root.resolve()
        if not path.is_relative_to(root):
            raise StorageError(
                "Invalid blob path (outside storage root)",
                detail={"container": container, "blob_name": blob_name},
            )
        return path

    def upload_json_gz(self, container: str, blob_name: str, data: dict[str, Any]) -> str:
        """Compress ``data`` as gzip+JSON and write it under the root dir."""
        path = self._blob_path(container, blob_name)
        compressed = gzip.compress(json.dumps(data, default=str).encode("utf-8"))
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(compressed)
        except OSError as exc:
            raise StorageError(
                "Local blob write failed",
                detail={"container": container, "blob_name": blob_name, "error": str(exc)},
            ) from exc
        _log.info(
            "blob_uploaded",
            backend="local",
            container=container,
            blob_name=blob_name,
            bytes=len(compressed),
        )
        return blob_name

    def download_json_gz(self, container: str, blob_name: str) -> dict[str, Any]:
        """Read and decompress a previously written blob."""
        path = self._blob_path(container, blob_name)
        try:
            raw = path.read_bytes()
        except FileNotFoundError as exc:
            raise StorageError(
                "Blob not found",
                detail={"container": container, "blob_name": blob_name},
            ) from exc
        except OSError as exc:
            raise StorageError(
                "Local blob read failed",
                detail={"container": container, "blob_name": blob_name, "error": str(exc)},
            ) from exc
        return json.loads(gzip.decompress(raw).decode("utf-8"))
