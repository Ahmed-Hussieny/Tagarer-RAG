"""
Credit usage service layer.

Handles per-query credit deduction, usage caps (daily/monthly),
low-balance warnings, and idempotent deduction orchestration.
"""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.metrics import CREDIT_USAGE_COUNTER
from app.core.wallet import deduct_credits, get_balance
from app.models.transaction import Transaction, TransactionType

logger = logging.getLogger(__name__)


async def check_usage_limits(
    user_id: str,
    db: AsyncSession,
) -> dict:
    """Check daily query limit and monthly spend limit.

    Args:
        user_id: Target user UUID.
        db: Async DB session.

    Returns:
        Dict with keys:
            allowed (bool): True if both limits pass.
            reason (str): Human-readable denial reason if not allowed.
            daily_used (int): Number of Q&A queries today.
            monthly_spent (float): Total credits spent this month.
    """
    now = datetime.now(UTC)
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    daily_used = 0
    monthly_spent = 0.0

    # -- Daily query limit ------------------------------------------------
    if settings.DAILY_QUERY_LIMIT > 0:
        stmt = select(func.count(Transaction.id)).where(
            Transaction.user_id == user_id,
            Transaction.transaction_type == TransactionType.DEDUCTION,
            Transaction.created_at >= today_start,
            Transaction.description.ilike("Q&A query%"),
        )
        result = await db.execute(stmt)
        daily_used = result.scalar() or 0

        if daily_used >= settings.DAILY_QUERY_LIMIT:
            logger.warning(
                "Daily limit hit: user=%s used=%d limit=%d",
                user_id,
                daily_used,
                settings.DAILY_QUERY_LIMIT,
            )
            return {
                "allowed": False,
                "reason": "Daily query limit reached. Please try again tomorrow.",
                "daily_used": daily_used,
                "monthly_spent": 0.0,
            }

    # -- Monthly spend limit ----------------------------------------------
    if settings.MONTHLY_SPEND_LIMIT > 0:
        month_start = today_start.replace(day=1)
        spend_stmt = select(func.sum(Transaction.amount)).where(
            Transaction.user_id == user_id,
            Transaction.transaction_type == TransactionType.DEDUCTION,
            Transaction.created_at >= month_start,
        )
        result = await db.execute(spend_stmt)
        raw = result.scalar() or 0
        monthly_spent = abs(float(raw))

        if monthly_spent >= settings.MONTHLY_SPEND_LIMIT:
            logger.warning(
                "Monthly limit hit: user=%s spent=%.2f limit=%.2f",
                user_id,
                monthly_spent,
                settings.MONTHLY_SPEND_LIMIT,
            )
            return {
                "allowed": False,
                "reason": "Monthly spend limit reached. Please upgrade your plan.",
                "daily_used": daily_used,
                "monthly_spent": monthly_spent,
            }

    return {
        "allowed": True,
        "daily_used": daily_used,
        "monthly_spent": monthly_spent,
    }


async def precheck_query_credits(user_id: str, cost: float, db: AsyncSession) -> str | None:
    """Return a denial reason if the user cannot pay `cost` now, else None.

    Call BEFORE an expensive paid call (LLM, transcription) so a user who cannot
    pay never burns compute. The actual charge still happens afterwards via
    deduct_query_credits().
    """
    limits = await check_usage_limits(user_id, db)
    if not limits["allowed"]:
        return limits["reason"]
    if await get_balance(user_id, db) < cost:
        return "Insufficient credits"
    return None


async def charge_answer(result: dict, user_id: str, cost: float, db: AsyncSession, *, charge,
                        action: str, description: str) -> tuple[float, bool, str | None, dict]:
    """Charge for an answer unless the pipeline marked it free. Returns (cost, success, error, metadata)."""
    if result.pop("_free", False):
        return 0.0, True, None, {"balance_after": await get_balance(user_id, db)}
    return cost, *await charge(user_id=user_id, cost=cost, db=db, action=action, description=description)


async def deduct_query_credits(
    user_id: str,
    cost: float,
    db: AsyncSession,
    *,
    action: str,
    description: str = "Q&A query",
) -> tuple[bool, str | None, dict]:
    """Deduct credits for a successful paid operation and commit the charge.

    Orchestration:
        1. Check daily / monthly usage caps.
        2. Verify sufficient balance.
        3. Deduct and COMMIT (the charge must not depend on any later step).
        4. Return low-balance warning if applicable.

    Args:
        user_id: Target user UUID.
        cost: Number of credits to deduct.
        db: Async DB session.
        action: Metric label, e.g. "search", "qa", "chat", "transcription".
        description: Human-readable transaction description.

    Returns:
        Tuple of (success, error_msg, metadata).
        Metadata keys:
            daily_used, monthly_spent, balance_after, warning (Optional[str]).
    """
    # 1. Usage limits
    limits = await check_usage_limits(user_id, db)
    if not limits["allowed"]:
        return False, limits["reason"], limits

    # 2. Unique key per call. A fresh UUID means two requests never collide;
    #    it does NOT deduplicate client retries of the same request.
    idempotency_key = f"deduct_{uuid.uuid4()}"

    # 3. Deduct
    try:
        tx = await deduct_credits(
            user_id=user_id,
            amount=cost,
            idempotency_key=idempotency_key,
            db=db,
            description=description,
        )
    except ValueError as exc:
        logger.warning("Deduction failed: user=%s cost=%.2f reason=%s", user_id, cost, exc)
        return False, str(exc), {}

    # Commit here so the charge persists regardless of what the caller does next
    # (e.g. analytics logging). Nothing is billed unless this commit succeeds.
    await db.commit()

    # 4. Record credit usage metric
    CREDIT_USAGE_COUNTER.labels(action=action).inc(cost)

    # 5. Low-balance warning
    balance_after = tx.balance_after
    warning: str | None = None
    if balance_after <= settings.LOW_BALANCE_THRESHOLD:
        warning = f"Low balance: {balance_after:.1f} credits remaining. Please recharge."
        logger.info("Low balance warning: user=%s balance=%.2f", user_id, balance_after)

    return (
        True,
        None,
        {
            "daily_used": limits.get("daily_used", 0),
            "monthly_spent": limits.get("monthly_spent", 0.0),
            "balance_after": balance_after,
            "warning": warning,
        },
    )
