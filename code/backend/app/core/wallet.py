"""
Wallet service layer.

Handles credit balance operations with row-level locking and
idempotency guarantees via idempotency_key deduplication.
"""

import logging
import uuid

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.transaction import Transaction, TransactionStatus, TransactionType
from app.models.user import User

logger = logging.getLogger(__name__)


async def get_transaction_by_idempotency_key(key: str, db: AsyncSession) -> Transaction | None:
    """Check if an idempotency key has already been used.

    Returns existing Transaction or None.
    """
    result = await db.execute(select(Transaction).where(Transaction.idempotency_key == key))
    return result.scalar_one_or_none()


async def get_balance(user_id: str, db: AsyncSession) -> float:
    """Return current credit balance for a user."""
    result = await db.execute(select(User.credit_balance).where(User.id == user_id))
    row = result.scalar_one_or_none()
    if row is None:
        raise ValueError(f"User {user_id} not found")
    return float(row)


async def set_balance(user_id: str, target_balance: float, db: AsyncSession, description: str) -> tuple[float, float, bool]:
    """Set a user's balance atomically and record the adjustment in the ledger."""
    result = await db.execute(select(User).where(User.id == user_id).with_for_update())
    user = result.scalar_one_or_none()
    if user is None:
        raise ValueError(f"User {user_id} not found")

    balance_before = round(float(user.credit_balance), 4)
    balance_after = round(float(target_balance), 4)
    if balance_before == balance_after:
        return balance_before, balance_after, False

    delta = balance_after - balance_before
    user.credit_balance = balance_after
    db.add(
        Transaction(
            id=str(uuid.uuid4()),
            user_id=user_id,
            transaction_type=TransactionType.BONUS if delta > 0 else TransactionType.DEDUCTION,
            amount=abs(delta),
            balance_before=balance_before,
            balance_after=balance_after,
            status=TransactionStatus.COMPLETED,
            description=description,
            idempotency_key=f"admin-balance-set-{uuid.uuid4()}",
        )
    )
    await db.flush()
    return balance_before, balance_after, True


async def add_credits(
    user_id: str,
    amount: float,
    idempotency_key: str,
    db: AsyncSession,
    description: str | None = None,
    stripe_payment_intent: str | None = None,
) -> Transaction:
    """Add credits to user account. Idempotent.

    Same idempotency_key returns existing transaction without
    double-charging the user.
    """
    # 1. Idempotency check
    existing = await get_transaction_by_idempotency_key(idempotency_key, db)
    if existing is not None:
        logger.info("Idempotency key %s already used, returning existing transaction %s", idempotency_key, existing.id)
        return existing

    # 2. Lock user row and get current balance
    result = await db.execute(select(User).where(User.id == user_id).with_for_update())
    user = result.scalar_one_or_none()
    if user is None:
        raise ValueError(f"User {user_id} not found")

    balance_before = user.credit_balance
    # A concurrent request may have posted this idempotency key while we waited.
    existing = await get_transaction_by_idempotency_key(idempotency_key, db)
    if existing is not None:
        return existing

    balance_after = round(balance_before + amount, 4)

    # 3. Update balance
    user.credit_balance = balance_after

    # 4. Create transaction record
    transaction = Transaction(
        id=str(uuid.uuid4()),
        user_id=user_id,
        transaction_type=TransactionType.RECHARGE,
        amount=amount,
        balance_before=balance_before,
        balance_after=balance_after,
        status=TransactionStatus.COMPLETED,
        description=description or f"Credit recharge of {amount} credits",
        stripe_payment_intent=stripe_payment_intent,
        idempotency_key=idempotency_key,
    )
    db.add(transaction)

    await db.flush()
    logger.info(
        "Credits added: user=%s amount=%s balance_before=%s balance_after=%s tx=%s",
        user_id,
        amount,
        balance_before,
        balance_after,
        transaction.id,
    )
    return transaction


async def deduct_credits(
    user_id: str,
    amount: float,
    idempotency_key: str,
    db: AsyncSession,
    description: str | None = None,
) -> Transaction:
    """Deduct credits from user account. Idempotent.

    Raises ValueError if insufficient balance.
    """
    # 1. Idempotency check
    existing = await get_transaction_by_idempotency_key(idempotency_key, db)
    if existing is not None:
        logger.info("Idempotency key %s already used, returning existing transaction %s", idempotency_key, existing.id)
        return existing

    # 2. Lock user row
    result = await db.execute(select(User).where(User.id == user_id).with_for_update())
    user = result.scalar_one_or_none()
    if user is None:
        raise ValueError(f"User {user_id} not found")

    # 3. Check sufficient balance
    if user.credit_balance < amount:
        raise ValueError(f"Insufficient credits: have {user.credit_balance}, need {amount}")

    balance_before = user.credit_balance
    balance_after = round(balance_before - amount, 4)

    # 4. Update balance
    user.credit_balance = balance_after

    # 5. Create transaction record
    transaction = Transaction(
        id=str(uuid.uuid4()),
        user_id=user_id,
        transaction_type=TransactionType.DEDUCTION,
        amount=amount,
        balance_before=balance_before,
        balance_after=balance_after,
        status=TransactionStatus.COMPLETED,
        description=description or f"Deduction of {amount} credits",
        stripe_payment_intent=None,
        idempotency_key=idempotency_key,
    )
    db.add(transaction)

    await db.flush()
    logger.info(
        "Credits deducted: user=%s amount=%s balance_before=%s balance_after=%s tx=%s",
        user_id,
        amount,
        balance_before,
        balance_after,
        transaction.id,
    )
    return transaction


async def get_transactions(
    user_id: str,
    db: AsyncSession,
    skip: int = 0,
    limit: int = 20,
) -> tuple[list[Transaction], int]:
    """Get paginated transaction history for a user.

    Returns (items, total_count).
    """
    # Total count
    count_result = await db.execute(select(func.count(Transaction.id)).where(Transaction.user_id == user_id))
    total = count_result.scalar() or 0

    # Paginated items, newest first
    result = await db.execute(
        select(Transaction)
        .where(Transaction.user_id == user_id)
        .order_by(Transaction.created_at.desc())
        .offset(skip)
        .limit(limit)
    )
    items = list(result.scalars().all())

    return items, total
