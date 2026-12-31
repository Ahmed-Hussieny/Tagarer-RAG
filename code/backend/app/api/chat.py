"""Chat API with per-session memory.

Multi-turn RAG chat with Redis session memory. Responses carry
`needs_human` when confidence is low or no retrieval evidence exists.
The API stays stateless; any embeddable chat widget is owned by the main app.

# Memory lives in Redis; follow-up questions use the RAG pipeline with that history.
"""

import asyncio
import logging
from app.core import library_store as library
import re

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import ClaimsUser, get_current_user
from app.core.chat_session import (
    append_message,
    get_catalog_offset,
    get_history,
    needs_human,
    new_session_id,
    set_catalog_offset,
)
from app.core.config import settings
from app.core.credit_usage import charge_answer, deduct_query_credits, precheck_query_credits
from app.core.database import get_db
from app.core.llm import LLMBusyError, LLMProviderError
from app.core.query_log import log_query
from app.core.rag import compute_confidence, is_source_followup, rag_query
from app.core.rate_limiter import limiter
from app.models.document import Document, DocumentStatus

router = APIRouter(prefix="/chat", tags=["chat"])

DETAIL_REQUEST_RE = re.compile(
    r"(?:بالتفصيل|بشكل\s+مفصل|شرح\s+موسع|كل\s+التفاصيل|اشرح|قارن|مقارنة|"
    r"تعارض|وكم|وما\s+(?:نسبة|معدل)|in\s+detail|detailed|comprehensive|"
    r"explain|compare|comparison|conflict|and\s+(?:what|how|which))",
    re.IGNORECASE,
)


async def _visible_previous_sources(history, user_id, selected, db):
    # An answer without sources ("not found") cites nothing: name those of the last answer that did.
    prior = next((message for message in reversed(history) if message.get("role") == "assistant"
                  and message.get("response_kind") != "social" and message.get("sources")), {})
    return await visible_sources(
        [source for source in prior.get("sources", []) if not selected or source["document_id"] == selected], user_id, db)


async def visible_sources(sources: list[dict], user_id: str, db: AsyncSession) -> list[dict]:
    """The sources this account may still read: published reports, shared files and its own files that still exist."""
    ids = {source["document_id"] for source in sources}
    library_ids = {ident for ident in ids if library.is_report(ident)}
    native_ids = ids - library_ids
    visible_ids = set()
    if library_ids:
        visible_ids.update(await asyncio.to_thread(library.published_ids, library_ids))
    if native_ids:
        visible_ids.update((await db.scalars(select(Document.id).where(
            Document.id.in_(native_ids), Document.status == DocumentStatus.INDEXED,
            or_(Document.is_shared.is_(True), Document.user_id == user_id),
        ))).all())
    return [source for source in sources if source["document_id"] in visible_ids]


def choose_chat_top_k(message: str, requested: int | None = None) -> int:
    """Use more evidence for broad/detail requests; honor explicit client choice."""
    if requested is not None:
        return requested
    return 14 if DETAIL_REQUEST_RE.search(message) else 8


class ChatIn(BaseModel):
    document_id: str | None = Field(None, pattern=r"^lib_[0-9a-f]{64}$")
    message: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = Field(None, description="Omit to start a new session")
    top_k: int | None = Field(None, ge=1, le=20)


@router.post(
    "/ask",
    summary="Multi-turn chat with session memory",
    responses={
        402: {"description": "Insufficient credits or usage limit reached"},
        503: {"description": "LLM busy; retry after the Retry-After header"},
    },
)
@limiter.limit("20/minute")
async def ask(
    request: Request,
    payload: ChatIn,
    current_user: ClaimsUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Answer with RAG + conversation history. Returns needs_human flag for
    low-confidence / no-evidence turns (escalation to a human agent).

    Charged per successful answer; the balance and usage limits are checked
    before the LLM runs so an unfunded user cannot burn compute.
    """
    selected = payload.document_id
    if selected and not await asyncio.to_thread(library.visible, [selected]):
        raise HTTPException(404, "Report unavailable")
    denied = await precheck_query_credits(current_user.id, settings.CREDIT_COST_PER_CHAT, db)
    if denied:
        raise HTTPException(status_code=status.HTTP_402_PAYMENT_REQUIRED, detail=denied)

    # Sessions are namespaced by user so a session_id alone grants no access.
    session_id = payload.session_id or new_session_id()
    scoped_id = f"{current_user.id}:{session_id}"

    # Invalidate old conversation context when publication permissions change.
    revision = await asyncio.to_thread(library.version)
    if revision or selected:
        scoped_id = f"{current_user.id}:{revision}:{selected or 'all'}:{session_id}"
    history = get_history(scoped_id)
    catalog_offset = get_catalog_offset(scoped_id)

    try:
        previous_sources = (
            await _visible_previous_sources(history, current_user.id, selected, db)
            if is_source_followup(payload.message) else None
        )
        result = await rag_query(
            query=payload.message,
            top_k=choose_chat_top_k(payload.message, payload.top_k),
            lang="auto",
            history=history,
            use_hybrid=True,
            use_hyde=False,
            user_id=current_user.id,
            catalog_offset=catalog_offset,
            previous_sources=previous_sources,
            **({"report_id": selected} if selected else {}),
        )
    except LLMBusyError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The model is busy. Please retry shortly.",
            headers={"Retry-After": "5"},
        )
    except LLMProviderError:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="تعذر تجهيز الإجابة الآن. لم يُخصم رصيدك، حاول مرة أخرى بعد قليل.",
        )
    except Exception:
        logging.getLogger(__name__).exception("Chat RAG request failed for user %s", current_user.id)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="حصلت مشكلة أثناء تجهيز الإجابة. لم يُخصم رصيدك، حاول مرة أخرى.",
        )

    if revision != await asyncio.to_thread(library.version):
        refs = {row["document_id"] for row in result.get("all_contexts", [])
                if library.is_report(row.get("document_id"))}
        if selected:
            refs.add(selected)
        if refs and not await asyncio.to_thread(library.visible, refs):
            raise HTTPException(409, "Report no longer available")
    cost, success, error, meta = await charge_answer(
        result,
        current_user.id,
        settings.CREDIT_COST_PER_CHAT,
        db,
        charge=deduct_query_credits,
        action="chat",
        description=f"Chat: {payload.message[:80]}...",
    )
    if not success:
        raise HTTPException(status_code=status.HTTP_402_PAYMENT_REQUIRED, detail=error or "Insufficient credits")

    answer = result.get("answer", "")
    if "_catalog_next_offset" in result:
        set_catalog_offset(scoped_id, result["_catalog_next_offset"])
    append_message(scoped_id, "user", payload.message)
    append_message(scoped_id, "assistant", answer, sources=result.get("sources"),
                   response_kind=result.get("response_kind"))

    # Confidence from retrieval quality for the handoff decision
    confidence = result.get("confidence", compute_confidence(result.get("sources", [])))
    handoff = result.get("needs_human", needs_human(confidence))

    # Log for analytics
    await log_query(
        user_id=current_user.id,
        query_text=payload.message,
        query_language="auto",
        response_text=answer,
        sources=result.get("sources", []),
        confidence_score=confidence,
        cost=cost,
        model_used=result.get("model"),
        cache_hit=False,
    )

    return {
        "session_id": session_id,
        "answer": answer,
        "sources": result.get("sources", []),
        "response_kind": result.get("response_kind"),
        "confidence": confidence,
        "needs_human": handoff,
        "model": result.get("model"),
        "credit_cost": cost,
        "balance_after": meta.get("balance_after", 0.0),
    }
