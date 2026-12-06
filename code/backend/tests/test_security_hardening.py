"""Regression tests for the post-refactor security fixes.

Covers: admin-only credit recharge, fail-closed Stripe webhook, the JWT trust
anchor validation, and semantic-cache versioning.
"""

from unittest.mock import AsyncMock, patch

import pytest
from pydantic import ValidationError

from app.api.deps import ClaimsUser, get_current_user
from app.core.config import Settings, settings
from app.main import app


class _User(ClaimsUser):
    pass


@pytest.fixture
def as_role(client):
    """ASGI client whose caller has the given role claim."""

    def _set(role: str):
        app.dependency_overrides[get_current_user] = lambda: ClaimsUser(id="u1", role=role)
        return client

    yield _set
    app.dependency_overrides.clear()


class TestWalletRecharge:
    async def test_non_admin_cannot_mint_credits(self, as_role):
        """SEC-WALLET-001: recharge used to be callable by any authenticated user."""
        client = as_role("user")
        r = await client.post("/api/v1/wallet/recharge", json={"amount": 1000000, "idempotency_key": "k1"})
        assert r.status_code == 403


class TestStripeWebhook:
    async def test_unsigned_webhook_rejected_outside_development(self, client, monkeypatch):
        """SEC-STRIPE-001: missing webhook secret must fail closed in production."""
        monkeypatch.setattr(settings, "ENVIRONMENT", "production")
        monkeypatch.setattr(settings, "STRIPE_WEBHOOK_SECRET", "")
        forged = {"type": "checkout.session.completed", "data": {"object": {"id": "cs_1", "metadata": {}}}}

        r = await client.post("/api/v1/wallet/stripe-webhook", json=forged)

        assert r.status_code == 503

    async def test_missing_signature_rejected_when_secret_is_set(self, client, monkeypatch):
        monkeypatch.setattr(settings, "ENVIRONMENT", "production")
        monkeypatch.setattr(settings, "STRIPE_WEBHOOK_SECRET", "whsec_test")

        r = await client.post("/api/v1/wallet/stripe-webhook", json={"type": "checkout.session.completed"})

        assert r.status_code == 400

    async def test_verified_checkout_credits_user(self, client, monkeypatch):
        """Live-run regression: stripe>=15 returns StripeObject (no dict .get()), so a
        verified checkout used to 500 and never credit. The verified event must be
        read as plain JSON."""
        import stripe
        from unittest.mock import MagicMock

        from app.core.database import get_db

        monkeypatch.setattr(settings, "ENVIRONMENT", "production")
        monkeypatch.setattr(settings, "STRIPE_WEBHOOK_SECRET", "whsec_test")
        event = {
            "id": "evt_1",
            "type": "checkout.session.completed",
            "data": {
                "object": {
                    "id": "cs_1",
                    "payment_intent": "pi_1",
                    "metadata": {"user_id": "u1", "amount_credits": "50"},
                }
            },
        }
        verified = stripe.StripeObject.construct_from(event, "sk_test")
        db = MagicMock()
        db.commit = AsyncMock()
        db.execute = AsyncMock()  # user-row provisioning insert
        app.dependency_overrides[get_db] = lambda: db
        try:
            with (
                patch("stripe.Webhook.construct_event", return_value=verified),
                patch("app.api.wallet.add_credits", AsyncMock(return_value=MagicMock(id="tx1"))) as add,
            ):
                r = await client.post(
                    "/api/v1/wallet/stripe-webhook", json=event, headers={"stripe-signature": "t=1,v1=abc"}
                )
        finally:
            app.dependency_overrides.clear()

        assert r.status_code == 200
        assert add.call_args.kwargs["amount"] == 50.0
        assert add.call_args.kwargs["idempotency_key"] == "stripe_cs_1"
        # Buyer may never have called the service: the webhook provisions the row first.
        assert db.execute.await_count == 1


class TestJwtTrustAnchor:
    def test_weak_or_default_secret_rejected_in_production(self):
        """SEC-CONFIG-001: the shared secret is the whole service's trust anchor."""
        with pytest.raises(ValidationError):
            Settings(ENVIRONMENT="production", JWT_SECRET_KEY="short")

        with pytest.raises(ValidationError):
            Settings(ENVIRONMENT="production", JWT_SECRET_KEY="changeme-rotate-in-production")

        strong = Settings(ENVIRONMENT="production", JWT_SECRET_KEY="a" * 48, POSTGRES_PASSWORD="db-secret")
        assert strong.JWT_SECRET_KEY == "a" * 48

    def test_development_keeps_placeholder_secret(self):
        assert Settings(ENVIRONMENT="development").JWT_SECRET_KEY == "changeme-rotate-in-production"

    def test_non_hs_algorithm_rejected(self):
        with pytest.raises(ValidationError):
            Settings(JWT_ALGORITHM="none")


class TestSemanticCacheVersioning:
    def test_cache_keys_are_versioned(self):
        """Stale entries must not survive a payload/scoring change (PERF-STALE-001)."""
        from app.core.semantic_cache import CACHE_VERSION, _key, _pattern

        assert CACHE_VERSION in _key([0.1, 0.2, 0.3])
        assert CACHE_VERSION in _pattern()


class TestDocumentFieldWhitelist:
    async def test_unknown_column_rejected(self):
        """SEC-SQL-001: the SET clause is concatenated, so keys are whitelisted."""
        from app.core.tasks import _update_document

        with pytest.raises(ValueError, match="Unsupported document fields"):
            await _update_document("doc-1", chunk_count=1, malicious="1=1")

    async def test_allowed_columns_still_update(self):
        from app.core.tasks import _update_document

        with patch("app.core.tasks.async_session") as mock_session:
            mock_session.return_value.__aenter__.return_value.execute = AsyncMock()
            mock_session.return_value.__aenter__.return_value.commit = AsyncMock()
            await _update_document("doc-1", chunk_count=3, status="indexed")
