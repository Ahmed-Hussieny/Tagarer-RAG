import asyncio
import io
import os

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Request, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import ClaimsUser, get_current_user, require_role
from app.core.database import get_db
from app.core.rate_limiter import limiter
from app.core.storage import delete_file, upload_file
from app.models.document import Document, DocumentStatus
from app.schemas.document import DocumentResponse


def _trigger_indexing(background_tasks: BackgroundTasks, document_id: str, s3_key: str, filename: str) -> None:
    """Queue indexing on FastAPI BackgroundTasks."""
    import logging

    from app.core.tasks import index_document

    background_tasks.add_task(index_document, document_id, s3_key, filename)
    logging.info("Background indexing queued for %s", document_id)


router = APIRouter(prefix="/upload", tags=["upload"])

MAX_FILE_SIZE = 100 * 1024 * 1024
READ_CHUNK = 1024 * 1024
TYPE_MAP = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "txt": "text/plain",
}


def _signature_ok(ext: str, content: bytes) -> bool:
    """Check the bytes match the claimed type; the extension alone is spoofable."""
    if ext == "pdf":
        return content.startswith(b"%PDF-")
    if ext == "docx":  # OOXML is a zip container
        return content.startswith(b"PK\x03\x04")
    if b"\x00" in content:
        return False
    # Plain text: UTF-8 (optionally BOM-prefixed) or Windows-1256 Arabic exports.
    try:
        content.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            content.decode("cp1256")
        except UnicodeDecodeError:
            return False
    return True


async def _store_document(
    file: UploadFile,
    background_tasks: BackgroundTasks,
    current_user: ClaimsUser,
    db: AsyncSession,
    *,
    is_shared: bool,
) -> DocumentResponse:
    if not file.filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No filename provided")

    ext = os.path.splitext(file.filename)[1].lstrip(".").lower()
    if ext not in TYPE_MAP:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File type '{ext}' not allowed. Allowed: {', '.join(sorted(TYPE_MAP))}",
        )

    # Enforce the size limit while reading so an oversized body is never buffered whole.
    buf = bytearray()
    while chunk := await file.read(READ_CHUNK):
        buf.extend(chunk)
        if len(buf) > MAX_FILE_SIZE:
            raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="File exceeds 100MB limit")
    content = bytes(buf)

    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty file")
    if not _signature_ok(ext, content):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"File content does not match '{ext}'")

    s3_key = await asyncio.to_thread(upload_file, current_user.id, file.filename, io.BytesIO(content), TYPE_MAP[ext])
    doc = Document(
        user_id=current_user.id,
        is_shared=is_shared,
        filename=s3_key,
        original_filename=file.filename,
        file_type=ext,
        file_size=len(content),
        s3_key=s3_key,
        status=DocumentStatus.PENDING,
    )
    db.add(doc)
    await db.commit()
    await db.refresh(doc)
    _trigger_indexing(background_tasks, str(doc.id), doc.s3_key, doc.original_filename)

    return DocumentResponse(
        id=doc.id,
        filename=doc.filename,
        original_filename=doc.original_filename,
        file_type=doc.file_type,
        file_size=doc.file_size,
        status=doc.status.value,
        chunk_count=doc.chunk_count,
        page_count=doc.page_count,
        summary=doc.summary,
        language=doc.language,
        created_at=doc.created_at,
    )


@router.post(
    "/",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a private document",
    description="Upload a PDF, DOCX, or TXT document owned by the current user.",
)
@limiter.limit("10/minute")
async def upload_document(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    current_user: ClaimsUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await _store_document(file, background_tasks, current_user, db, is_shared=False)


@router.post(
    "/shared",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a shared reference document",
    description="Upload a PDF, DOCX, or TXT document available to all users. Admin only.",
)
@limiter.limit("10/minute")
async def upload_shared_document(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    current_user: ClaimsUser = Depends(require_role("admin")),
    db: AsyncSession = Depends(get_db),
):
    return await _store_document(file, background_tasks, current_user, db, is_shared=True)


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document",
    description="Remove a document and its associated file from storage. Rate limited to 10 requests per minute.",
)
@limiter.limit("10/minute")
async def delete_document(
    request: Request,
    document_id: str,
    current_user: ClaimsUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    from sqlalchemy import select

    result = await db.execute(select(Document).where(Document.id == document_id, Document.user_id == current_user.id))
    doc = result.scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    await asyncio.to_thread(delete_file, doc.s3_key)
    await db.delete(doc)
    await db.commit()
