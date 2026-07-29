"""Blob storage adapters: BlobStorage Protocol + Azure and local-disk backends."""

from ira.adapters.storage.azure_blob import AzureBlobStorage
from ira.adapters.storage.base import BlobStorage
from ira.adapters.storage.local import LocalBlobStorage
from ira.core.settings import Settings


def blob_storage_from_settings(settings: Settings) -> BlobStorage:
    """Build the configured storage backend (``settings.storage_backend``)."""
    if settings.storage_backend == "azure":
        return AzureBlobStorage(settings.azure_storage_connection_string)
    return LocalBlobStorage(settings.local_storage_dir)


__all__ = [
    "AzureBlobStorage",
    "BlobStorage",
    "LocalBlobStorage",
    "blob_storage_from_settings",
]
