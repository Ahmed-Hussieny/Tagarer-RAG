from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.core.wallet import set_balance
from app.models.transaction import TransactionType


@pytest.mark.asyncio
async def test_set_balance_records_bonus_adjustment():
    user = SimpleNamespace(id="u1", credit_balance=2.0)
    db = MagicMock()
    db.execute = AsyncMock(return_value=SimpleNamespace(scalar_one_or_none=lambda: user))
    db.flush = AsyncMock()

    before, after, changed = await set_balance("u1", 10, db, "ClientUser sync")

    transaction = db.add.call_args.args[0]
    assert (before, after, changed) == (2.0, 10.0, True)
    assert user.credit_balance == 10.0
    assert transaction.transaction_type == TransactionType.BONUS
    assert transaction.amount == 8.0
    assert transaction.balance_before == 2.0
    assert transaction.balance_after == 10.0
    db.flush.assert_awaited_once()


@pytest.mark.asyncio
async def test_set_balance_records_deduction_adjustment():
    user = SimpleNamespace(id="u1", credit_balance=15.0)
    db = MagicMock()
    db.execute = AsyncMock(return_value=SimpleNamespace(scalar_one_or_none=lambda: user))
    db.flush = AsyncMock()

    before, after, changed = await set_balance("u1", 10, db, "ClientUser sync")

    transaction = db.add.call_args.args[0]
    assert (before, after, changed) == (15.0, 10.0, True)
    assert user.credit_balance == 10.0
    assert transaction.transaction_type == TransactionType.DEDUCTION
    assert transaction.amount == 5.0
    assert transaction.balance_before == 15.0
    assert transaction.balance_after == 10.0
    db.flush.assert_awaited_once()


@pytest.mark.asyncio
async def test_set_balance_same_amount_does_not_create_transaction():
    user = SimpleNamespace(id="u1", credit_balance=10.0)
    db = MagicMock()
    db.execute = AsyncMock(return_value=SimpleNamespace(scalar_one_or_none=lambda: user))
    db.flush = AsyncMock()

    before, after, changed = await set_balance("u1", 10, db, "ClientUser sync")

    assert (before, after, changed) == (10.0, 10.0, False)
    db.add.assert_not_called()
    db.flush.assert_not_awaited()
