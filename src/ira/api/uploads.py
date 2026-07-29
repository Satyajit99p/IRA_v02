"""Shared upload validation for API routes.

Consolidates the filename/extension/empty/size checks that were repeated in
the files, documents, and reconciliation routes.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from fastapi import HTTPException, UploadFile, status


async def read_validated_upload(
    file: UploadFile,
    *,
    max_bytes: int,
    allowed_extensions: Sequence[str] | None = None,
) -> bytes:
    """Read an upload after validating filename, extension, and size.

    ``allowed_extensions=None`` skips the extension check (routes that
    delegate type validation to a service layer).
    Raises HTTPException 400 on any violation.
    """
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="No filename provided"
        )

    if allowed_extensions is not None:
        extension = Path(file.filename).suffix.lower()
        if extension not in allowed_extensions:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File type not allowed. Allowed types: "
                + ", ".join(allowed_extensions),
            )

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty file")
    if len(contents) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File too large. Maximum size: {max_bytes} bytes",
        )
    return contents
