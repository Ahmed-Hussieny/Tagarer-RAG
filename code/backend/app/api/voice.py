"""Voice transcription endpoint.

Transcribes audio through the OpenAI audio API over httpx, so no extra SDK is
needed. Returns a clear error when no API key is configured.
"""

import logging

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import ClaimsUser, get_current_user
from app.core.config import settings
from app.core.credit_usage import deduct_query_credits, precheck_query_credits
from app.core.database import get_db
from app.core.metrics import VOICE_TRANSCRIPTIONS
from app.core.rate_limiter import limiter

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/voice", tags=["voice"])

MAX_AUDIO_SIZE = 25 * 1024 * 1024  # Whisper API limit
SUPPORTED_TYPES = {"audio/mpeg", "audio/mp4", "audio/wav", "audio/webm", "audio/ogg", "audio/x-wav"}


@router.post(
    "/transcribe",
    summary="Transcribe audio",
    description="Upload an audio file, get back the transcribed text. Uses OpenAI Whisper API. Charged per successful transcription. Rate limited to 10 requests per minute.",
    responses={402: {"description": "Insufficient credits or usage limit reached"}},
)
@limiter.limit("10/minute")
async def transcribe(
    request: Request,
    file: UploadFile,
    current_user: ClaimsUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Transcribe an audio file to text via the Whisper API."""
    if not settings.OPENAI_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Voice transcription is not configured. Set OPENAI_API_KEY to enable it.",
        )

    # Refuse before paying OpenAI if the user cannot be charged for it.
    denied = await precheck_query_credits(current_user.id, settings.CREDIT_COST_PER_TRANSCRIPTION, db)
    if denied:
        raise HTTPException(status_code=status.HTTP_402_PAYMENT_REQUIRED, detail=denied)

    content = await file.read()
    if len(content) > MAX_AUDIO_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Audio file exceeds 25MB limit",
        )

    # Browsers often send e.g. "audio/webm;codecs=opus" — match the base type
    if file.content_type:
        base_type = file.content_type.split(";")[0].strip()
        if base_type not in SUPPORTED_TYPES:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported audio type: {file.content_type}",
            )

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                "https://api.openai.com/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {settings.OPENAI_API_KEY}"},
                files={"file": (file.filename or "audio.webm", content, file.content_type or "audio/webm")},
                data={"model": "whisper-1"},
            )
        if resp.status_code != 200:
            logger.warning("Whisper API error %s: %s", resp.status_code, resp.text[:300])
            VOICE_TRANSCRIPTIONS.labels(status="failed").inc()
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Transcription service error",
            )
        text = resp.json().get("text", "").strip()
        success, error, _ = await deduct_query_credits(
            user_id=current_user.id,
            cost=settings.CREDIT_COST_PER_TRANSCRIPTION,
            db=db,
            action="transcription",
            description="Voice transcription",
        )
        if not success:
            raise HTTPException(status_code=status.HTTP_402_PAYMENT_REQUIRED, detail=error or "Insufficient credits")
        VOICE_TRANSCRIPTIONS.labels(status="success").inc()
        return {"text": text}
    except httpx.RequestError as exc:
        logger.warning("Whisper API unreachable: %s", exc)
        VOICE_TRANSCRIPTIONS.labels(status="failed").inc()
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Transcription service unavailable",
        )
