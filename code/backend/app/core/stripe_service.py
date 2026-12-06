"""
Stripe Checkout service layer.

Handles creation of Stripe Checkout Sessions for credit purchases.
"""

import logging

import stripe
from stripe._error import StripeError

from app.core.config import settings

logger = logging.getLogger(__name__)


async def create_checkout_session(
    user_id: str,
    amount_credits: float,
    success_url: str,
    cancel_url: str,
    idempotency_key: str,
) -> dict:
    """Create a Stripe Checkout Session for credit purchase.

    Args:
        user_id: Tagarer user ID (stored in metadata for webhook).
        amount_credits: Number of credits to purchase (e.g. 100).
        success_url: Redirect URL after successful payment.
        cancel_url: Redirect URL if user cancels payment.
        idempotency_key: Unique key for idempotent session creation.

    Returns:
        Dict with 'session_id' and 'url' for redirect.

    Raises:
        RuntimeError: If STRIPE_SECRET_KEY is not configured.
        stripe.error.StripeError: On Stripe API failure.
    """
    if not settings.STRIPE_SECRET_KEY:
        raise RuntimeError("STRIPE_SECRET_KEY is not configured. Set it in environment or .env file.")

    # Calculate unit amount in cents (e.g. 100 credits x $0.10 = $10.00 = 1000 cents)
    unit_amount_cents = int(round(amount_credits * settings.STRIPE_PRICE_PER_CREDIT * 100))

    if unit_amount_cents <= 0:
        raise ValueError("Computed amount must be greater than zero cents.")

    stripe.api_key = settings.STRIPE_SECRET_KEY

    try:
        session = stripe.checkout.Session.create(
            idempotency_key=idempotency_key,
            mode="payment",
            payment_method_types=["card"],
            line_items=[
                {
                    "price_data": {
                        "currency": "usd",
                        "product_data": {
                            "name": f"{amount_credits} Tagarer Credits",
                            "description": f"Purchase of {amount_credits} credits for AI-powered document analysis and search.",
                        },
                        "unit_amount": unit_amount_cents,
                    },
                    "quantity": 1,
                }
            ],
            metadata={
                "user_id": user_id,
                "amount_credits": str(amount_credits),
            },
            success_url=success_url,
            cancel_url=cancel_url,
        )

        logger.info(
            "Stripe Checkout Session created: session=%s user=%s credits=%s",
            session.id,
            user_id,
            amount_credits,
        )

        return {
            "session_id": session.id,
            "url": session.url,
        }

    except StripeError as exc:
        logger.error(
            "Stripe Checkout Session creation failed: user=%s credits=%s error=%s",
            user_id,
            amount_credits,
            exc,
        )
        raise
