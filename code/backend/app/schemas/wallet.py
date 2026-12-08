from datetime import datetime

from pydantic import BaseModel, Field


class BalanceResponse(BaseModel):
    """Current user credit balance."""

    balance: float
    currency: str = "credits"


class RechargeRequest(BaseModel):
    """Add credits to a user account (admin only). Idempotent via idempotency_key."""

    target_user_id: str | None = Field(
        None, description="User ID to credit; defaults to the calling admin when omitted"
    )
    amount: float = Field(gt=0, description="Amount to add in credits")
    idempotency_key: str = Field(min_length=1, description="Unique key to prevent duplicate charges")
    stripe_payment_intent: str | None = None


class ClientUserSyncItem(BaseModel):
    """Identity copied from the main Tagarer ClientUser collection."""

    id: str = Field(min_length=1, max_length=255)
    email: str = Field(min_length=1, max_length=255)
    full_name: str = Field(default="", max_length=255)


class ClientUserSyncRequest(BaseModel):
    """Sync one bounded page of main-app users and set their AI balance."""

    users: list[ClientUserSyncItem] = Field(min_length=1, max_length=100)
    target_balance: float = Field(default=10, ge=0, le=10000)


class DeductRequest(BaseModel):
    """Deduct credits from a user account. Admin role claim required."""

    target_user_id: str = Field(
        min_length=1, description="User ID to deduct credits from (identity owned by the main Tagarer app)"
    )
    amount: float = Field(gt=0, description="Amount to deduct in credits")
    description: str = Field(max_length=255, description="Reason for deduction")
    idempotency_key: str = Field(min_length=1, description="Unique key to prevent duplicate deductions")


class RechargeResponse(BaseModel):
    """Result of a credit recharge operation."""

    transaction_id: str
    amount: float
    balance_before: float
    balance_after: float
    status: str
    idempotency_key: str


class TransactionResponse(BaseModel):
    """Single transaction record."""

    id: str
    transaction_type: str
    amount: float
    balance_before: float
    balance_after: float
    status: str
    description: str | None = None
    stripe_payment_intent: str | None = None
    idempotency_key: str
    created_at: datetime


class TransactionListResponse(BaseModel):
    """Paginated list of transactions."""

    items: list[TransactionResponse]
    total: int
    skip: int
    limit: int


class CreateCheckoutRequest(BaseModel):
    """Request to create a Stripe Checkout Session for credit purchase."""

    amount_credits: float = Field(gt=0, le=10000, description="Number of credits to purchase")
    success_url: str | None = Field(None, description="Override success redirect URL")
    cancel_url: str | None = Field(None, description="Override cancel redirect URL")


class CreateCheckoutResponse(BaseModel):
    """Response containing Stripe Checkout Session details."""

    session_id: str
    url: str
