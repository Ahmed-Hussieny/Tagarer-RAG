"""
Wallet API endpoints.

Handles credit balance queries, recharge, deduction (admin),
transaction history, Stripe checkout session creation,
and Stripe webhook ingestion.
"""

import json
import logging
import uuid
from urllib.parse import urlparse

import stripe
from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from stripe._error import StripeError

from app.api.deps import ClaimsUser, get_current_user, require_role
from app.core.config import settings
from app.core.database import get_db
from app.core.rate_limiter import limiter
from app.core.stripe_service import create_checkout_session
from app.core.wallet import add_credits, deduct_credits, get_balance, get_transactions, set_balance
from app.models.user import User
from app.schemas.wallet import (
    BalanceResponse,
    ClientUserSyncRequest,
    CreateCheckoutRequest,
    CreateCheckoutResponse,
    DeductRequest,
    RechargeRequest,
    RechargeResponse,
    TransactionListResponse,
    TransactionResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/wallet", tags=["wallet"])


def _is_allowed_redirect(url: str) -> bool:
    """M5: redirect URLs must be same-origin with a configured CORS origin.

    Stops checkout from becoming an open redirect. "*" in CORS_ORIGINS is not an
    origin, so with a wildcard only the server-configured default URLs are used.
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return False
    allowed = {o.strip().rstrip("/") for o in settings.CORS_ORIGINS.split(",") if o.strip() and o.strip() != "*"}
    return f"{parsed.scheme}://{parsed.netloc}" in allowed


@router.get("/balance", response_model=BalanceResponse)
@limiter.limit("30/minute")
async def get_balance_endpoint(
    request: Request,
    current_user: ClaimsUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Return current credit balance for authenticated user."""
    balance = await get_balance(current_user.id, db)
    return BalanceResponse(balance=balance)


@router.post("/recharge", response_model=RechargeResponse, status_code=status.HTTP_201_CREATED)
@limiter.limit("10/minute")
async def recharge_endpoint(
    request: Request,
    body: RechargeRequest,
    current_user: ClaimsUser = Depends(require_role("admin")),
    db: AsyncSession = Depends(get_db),
):
    """Add credits to a user account. Admin role claim required. Idempotent.

    Admin-only: previously any authenticated caller could mint credits to
    themselves with an unverified `stripe_payment_intent`.
    Paid top-ups arrive through the signature-verified Stripe webhook instead.
    Use the same idempotency_key to safely retry without double charge.
    """
    try:
        tx = await add_credits(
            user_id=body.target_user_id or current_user.id,
            amount=body.amount,
            idempotency_key=body.idempotency_key,
            db=db,
            description=f"Recharge of {body.amount} credits",
            stripe_payment_intent=body.stripe_payment_intent,
        )
        await db.commit()
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))

    return RechargeResponse(
        transaction_id=tx.id,
        amount=tx.amount,
        balance_before=tx.balance_before,
        balance_after=tx.balance_after,
        status=tx.status.value,
        idempotency_key=tx.idempotency_key,
    )


@router.post("/sync-client-users")
@limiter.limit("30/minute")
async def sync_client_users_endpoint(
    request: Request,
    body: ClientUserSyncRequest,
    current_user: ClaimsUser = Depends(require_role("admin")),
    db: AsyncSession = Depends(get_db),
):
    """Admin-only batch sync from the main MongoDB ClientUser collection."""
    users_by_id = {item.id: item for item in body.users}
    user_ids = list(users_by_id)
    existing_ids = set(
        (await db.execute(select(User.id).where(User.id.in_(user_ids)))).scalars().all()
    )
    values = [
        {
            "id": item.id,
            "email": item.email,
            "full_name": item.full_name,
            "is_active": True,
            "credit_balance": 0.0,
        }
        for item in users_by_id.values()
    ]
    insert_stmt = pg_insert(User).values(values)
    await db.execute(
        insert_stmt.on_conflict_do_update(
            index_elements=[User.id],
            set_={
                "email": insert_stmt.excluded.email,
                "full_name": insert_stmt.excluded.full_name,
            },
        )
    )

    changed = 0
    for user_id in user_ids:
        _, _, did_change = await set_balance(
            user_id,
            body.target_balance,
            db,
            description=f"ClientUser sync: balance set to {body.target_balance:g} credits",
        )
        changed += int(did_change)

    await db.commit()
    return {
        "synced": len(user_ids),
        "created": len(set(user_ids) - existing_ids),
        "balance_changed": changed,
        "target_balance": body.target_balance,
    }


@router.post("/deduct", response_model=RechargeResponse, status_code=status.HTTP_201_CREATED)
@limiter.limit("10/minute")
async def deduct_endpoint(
    request: Request,
    body: DeductRequest,
    current_user: ClaimsUser = Depends(require_role("admin")),
    db: AsyncSession = Depends(get_db),
):
    """Deduct credits from the target user account. Admin role claim required. Idempotent."""
    try:
        tx = await deduct_credits(
            user_id=body.target_user_id,
            amount=body.amount,
            idempotency_key=body.idempotency_key,
            db=db,
            description=body.description,
        )
        await db.commit()
    except ValueError as exc:
        # Distinguish insufficient credits from user-not-found
        if "Insufficient" in str(exc):
            raise HTTPException(status_code=status.HTTP_402_PAYMENT_REQUIRED, detail=str(exc))
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))

    return RechargeResponse(
        transaction_id=tx.id,
        amount=tx.amount,
        balance_before=tx.balance_before,
        balance_after=tx.balance_after,
        status=tx.status.value,
        idempotency_key=tx.idempotency_key,
    )


@router.get("/transactions", response_model=TransactionListResponse)
@limiter.limit("30/minute")
async def get_transactions_endpoint(
    request: Request,
    skip: int = 0,
    limit: int = 20,
    current_user: ClaimsUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Return paginated transaction history for authenticated user."""
    items, total = await get_transactions(
        user_id=current_user.id,
        db=db,
        skip=skip,
        limit=limit,
    )

    return TransactionListResponse(
        items=[
            TransactionResponse(
                id=t.id,
                transaction_type=t.transaction_type.value,
                amount=t.amount,
                balance_before=t.balance_before,
                balance_after=t.balance_after,
                status=t.status.value,
                description=t.description,
                stripe_payment_intent=t.stripe_payment_intent,
                idempotency_key=t.idempotency_key,
                created_at=t.created_at,
            )
            for t in items
        ],
        total=total,
        skip=skip,
        limit=limit,
    )


@router.post("/create-checkout", response_model=CreateCheckoutResponse)
@limiter.limit("5/minute")
async def create_checkout_session_endpoint(
    request: Request,
    body: CreateCheckoutRequest,
    current_user: ClaimsUser = Depends(get_current_user),
):
    """Create Stripe Checkout Session for credit purchase.

    User is redirected to Stripe for payment.
    On successful payment, Stripe webhook adds credits to account.
    """
    success_url = body.success_url or settings.STRIPE_SUCCESS_URL
    cancel_url = body.cancel_url or settings.STRIPE_CANCEL_URL
    if not (_is_allowed_redirect(success_url) and _is_allowed_redirect(cancel_url)):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Redirect URL not allowed")
    idempotency_key = f"checkout_{uuid.uuid4()}"

    try:
        result = await create_checkout_session(
            user_id=current_user.id,
            amount_credits=body.amount_credits,
            success_url=success_url,
            cancel_url=cancel_url,
            idempotency_key=idempotency_key,
        )
    except RuntimeError:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Payment service configuration error.",
        )
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid credit amount.",
        )
    except StripeError:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Payment service temporarily unavailable.",
        )

    return CreateCheckoutResponse(**result)


@router.post("/stripe-webhook", include_in_schema=False)
@limiter.limit("20/minute")
async def stripe_webhook(
    request: Request,
    db: AsyncSession = Depends(get_db),
):
    """Handle Stripe webhook events.

    Verifies signature when STRIPE_WEBHOOK_SECRET is set.
    Processes checkout.session.completed events to add credits.
    """
    payload = await request.body()
    sig_header = request.headers.get("stripe-signature")

    if not settings.STRIPE_SECRET_KEY:
        logger.warning("STRIPE_SECRET_KEY not set — webhook received but cannot verify or process")

    # Fail closed outside development: an unsigned webhook would let anyone forge a
    # checkout.session.completed event and grant themselves credits.
    if settings.STRIPE_WEBHOOK_SECRET:
        if not sig_header:
            logger.warning("Stripe webhook signature missing")
            raise HTTPException(status_code=400, detail="Missing signature")
        stripe.api_key = settings.STRIPE_SECRET_KEY or ""
        try:
            # Verification only: stripe>=15 returns StripeObject, which has no dict .get().
            # The raw body was just signature-checked, so parse it as plain JSON.
            stripe.Webhook.construct_event(payload, sig_header, settings.STRIPE_WEBHOOK_SECRET)
            event = json.loads(payload)
        except ValueError:
            logger.warning("Stripe webhook invalid payload")
            raise HTTPException(status_code=400, detail="Invalid payload")
        except stripe._error.SignatureVerificationError:
            logger.warning("Stripe webhook signature invalid")
            raise HTTPException(status_code=400, detail="Invalid signature")
    elif settings.ENVIRONMENT == "development":
        if sig_header:
            logger.warning("STRIPE_WEBHOOK_SECRET not set — signature ignored in development")
        # Dev mode only: parse directly so local testing needs no Stripe account
        event = json.loads(payload)
    else:
        logger.error("STRIPE_WEBHOOK_SECRET not set — refusing unsigned webhook")
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Webhook verification unavailable")

    if event["type"] == "checkout.session.completed":
        session = event["data"]["object"]
        user_id = session.get("metadata", {}).get("user_id")
        amount_credits_str = session.get("metadata", {}).get("amount_credits", "0")
        stripe_payment_intent = session.get("payment_intent", "")

        try:
            amount_credits = float(amount_credits_str)
        except (ValueError, TypeError):
            amount_credits = 0.0

        if user_id and amount_credits > 0:
            idempotency_key = f"stripe_{session['id']}"
            try:
                # A paid checkout must credit even if the buyer never called this service.
                # Provision the row first (idempotent, same shape as deps._provision_user);
                # add_credits stays strict, so admin recharge still 404s on unknown users.
                await db.execute(
                    pg_insert(User)
                    .values(
                        id=user_id, email=f"{user_id}@users.invalid", full_name="", is_active=True, credit_balance=0.0
                    )
                    .on_conflict_do_nothing()
                )
                tx = await add_credits(
                    user_id=user_id,
                    amount=amount_credits,
                    idempotency_key=idempotency_key,
                    db=db,
                    description=f"Stripe purchase: {amount_credits} credits",
                    stripe_payment_intent=stripe_payment_intent,
                )
                await db.commit()
                logger.info(
                    "Credits added via Stripe: user=%s amount=%s tx=%s",
                    user_id,
                    amount_credits,
                    tx.id,
                )
            except Exception as exc:
                # Returning 500 makes Stripe retry. Crediting is idempotent on
                # stripe_{session_id}, so a retry cannot double-credit.
                await db.rollback()
                logger.exception(
                    "Stripe webhook credit add failed: user=%s amount=%s error=%s",
                    user_id,
                    amount_credits,
                    exc,
                )
                raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Credit add failed")
        else:
            logger.warning(
                "Stripe webhook missing user_id or amount_credits: session=%s",
                session.get("id"),
            )
    elif event["type"] == "checkout.session.expired":
        logger.info("Stripe checkout session expired: %s", event["data"]["object"].get("id"))
    else:
        logger.debug("Stripe webhook unhandled event type: %s", event["type"])

    return {"status": "received"}
