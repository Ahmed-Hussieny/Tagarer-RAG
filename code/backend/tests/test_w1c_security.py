"""Regression tests for the W1-C security/authz fixes.

Covers: workspace owner-role grant + query ownership (SEC-AUTHZ-006, M1),
checkout redirect allow-list and idempotency key (M5), Stripe webhook retry
on failure (L1), upload content checks (L4), CSV formula injection (L5),
generic 500s (L7), trends scope (M2), interaction document check (L6).
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.api.deps import ClaimsUser, get_current_user
from app.api.upload import _signature_ok
from app.core.config import settings
from app.core.insights import export_csv
from app.core.database import get_db
from app.main import app


class FakeDB:
    """Minimal AsyncSession stand-in. Records executed statements."""

    def __init__(self, scalar=None):
        self.scalar = scalar
        self.statements = []

    async def execute(self, stmt):
        self.statements.append(stmt)
        res = MagicMock()
        res.scalar_one_or_none.return_value = self.scalar
        res.scalars.return_value.all.return_value = []
        return res

    async def commit(self):
        pass

    async def rollback(self):
        pass

    async def refresh(self, obj):
        pass

    def add(self, obj):
        pass


@pytest.fixture
def as_user(client):
    """Authenticate as a user with the given id/role and inject a fake DB."""

    def _set(user_id: str = "u1", role: str = "user", db: FakeDB | None = None):
        app.dependency_overrides[get_current_user] = lambda: ClaimsUser(id=user_id, role=role)
        app.dependency_overrides[get_db] = lambda: db or FakeDB()
        return client

    yield _set
    app.dependency_overrides.clear()


class TestWorkspaceAuthz:
    async def test_admin_cannot_grant_owner_role(self, as_user):
        """SEC-AUTHZ-006: only the workspace owner may add another owner."""
        client = as_user(user_id="admin1")
        ws = SimpleNamespace(owner_id="owner1")
        with patch("app.api.workspaces._require_admin", AsyncMock(return_value=ws)):
            r = await client.post("/api/v1/workspaces/w1/members", json={"user_id": "u2", "role": "owner"})
        assert r.status_code == 403

    async def test_admin_can_still_grant_admin_role(self, as_user):
        client = as_user(user_id="admin1", db=FakeDB(scalar=None))
        ws = SimpleNamespace(owner_id="owner1")
        with patch("app.api.workspaces._require_admin", AsyncMock(return_value=ws)):
            r = await client.post("/api/v1/workspaces/w1/members", json={"user_id": "u2", "role": "admin"})
        # Passed the role check; fails later only because the fake target user does not exist.
        assert r.status_code == 404

    async def test_owner_can_grant_owner_role(self, as_user):
        client = as_user(user_id="owner1", db=FakeDB(scalar=None))
        ws = SimpleNamespace(owner_id="owner1")
        with patch("app.api.workspaces._require_admin", AsyncMock(return_value=ws)):
            r = await client.post("/api/v1/workspaces/w1/members", json={"user_id": "u2", "role": "owner"})
        assert r.status_code == 404  # reached the user lookup, so the owner-role check passed

    async def test_share_query_requires_query_ownership(self, as_user):
        """M1: sharing someone else's query must look like 'not found'."""
        db = FakeDB(scalar=None)
        client = as_user(user_id="u1", db=db)
        with patch("app.api.workspaces._get_workspace_or_403", AsyncMock()):
            r = await client.post("/api/v1/workspaces/w1/queries", json={"query_id": "q-other"})
        assert r.status_code == 404
        assert "user_id" in str(db.statements[0])

    async def test_annotate_requires_query_ownership(self, as_user):
        """M1: annotating with someone else's query must look like 'not found'."""
        db = FakeDB(scalar=None)
        client = as_user(user_id="u1", db=db)
        with patch("app.api.workspaces._get_workspace_or_403", AsyncMock()):
            r = await client.post("/api/v1/workspaces/w1/annotations", json={"query_id": "q-other", "comment": "hi"})
        assert r.status_code == 404
        assert "user_id" in str(db.statements[0])


class TestCheckoutRedirects:
    @pytest.fixture
    def stub_checkout(self):
        with patch(
            "app.api.wallet.create_checkout_session",
            AsyncMock(return_value={"session_id": "cs_1", "url": "https://stripe.test/c"}),
        ) as mock:
            yield mock

    async def test_external_success_url_rejected(self, as_user, stub_checkout):
        """M5: client-supplied redirect to a foreign host is an open redirect."""
        client = as_user()
        r = await client.post(
            "/api/v1/wallet/create-checkout",
            json={"amount_credits": 10, "success_url": "https://evil.example/steal"},
        )
        assert r.status_code == 400
        stub_checkout.assert_not_called()

    async def test_external_cancel_url_rejected(self, as_user, stub_checkout):
        client = as_user()
        r = await client.post(
            "/api/v1/wallet/create-checkout",
            json={"amount_credits": 10, "cancel_url": "javascript:alert(1)"},
        )
        assert r.status_code == 400

    async def test_configured_origin_accepted_and_key_is_random(self, as_user, stub_checkout, monkeypatch):
        monkeypatch.setattr(settings, "CORS_ORIGINS", "http://localhost:3000,https://app.tagarer.test")
        client = as_user()
        body = {
            "amount_credits": 10,
            "success_url": "https://app.tagarer.test/ok",
            "cancel_url": "http://localhost:3000/no",
        }
        r1 = await client.post("/api/v1/wallet/create-checkout", json=body)
        r2 = await client.post("/api/v1/wallet/create-checkout", json=body)
        assert r1.status_code == 200 and r2.status_code == 200
        key1 = stub_checkout.call_args_list[0].kwargs["idempotency_key"]
        key2 = stub_checkout.call_args_list[1].kwargs["idempotency_key"]
        assert key1 != key2
        assert key1.startswith("checkout_")

    async def test_wildcard_cors_rejects_client_overrides(self, as_user, stub_checkout, monkeypatch):
        monkeypatch.setattr(settings, "CORS_ORIGINS", "*")
        client = as_user()
        r = await client.post(
            "/api/v1/wallet/create-checkout",
            json={"amount_credits": 10, "success_url": "https://app.tagarer.test/ok"},
        )
        assert r.status_code == 400


class TestStripeWebhookRetry:
    async def test_credit_failure_returns_500_so_stripe_retries(self, client, monkeypatch):
        """L1: a swallowed failure returned 200 and Stripe never retried."""
        monkeypatch.setattr(settings, "ENVIRONMENT", "development")
        monkeypatch.setattr(settings, "STRIPE_WEBHOOK_SECRET", "")
        db = FakeDB()
        app.dependency_overrides[get_db] = lambda: db
        event = {
            "type": "checkout.session.completed",
            "data": {
                "object": {
                    "id": "cs_1",
                    "payment_intent": "pi_1",
                    "metadata": {"user_id": "u1", "amount_credits": "10"},
                }
            },
        }
        try:
            with patch("app.api.wallet.add_credits", AsyncMock(side_effect=RuntimeError("db down"))) as add:
                r = await client.post("/api/v1/wallet/stripe-webhook", json=event)
        finally:
            app.dependency_overrides.clear()
        assert r.status_code == 500
        # Retries are safe: crediting is keyed on the Stripe session id.
        assert add.call_args.kwargs["idempotency_key"] == "stripe_cs_1"


class TestUploadContent:
    @pytest.fixture
    def upload_client(self, as_user):
        return as_user()

    async def test_empty_file_rejected(self, upload_client):
        r = await upload_client.post("/api/v1/upload/", files={"file": ("a.txt", b"", "text/plain")})
        assert r.status_code == 400

    async def test_renamed_executable_rejected(self, upload_client):
        """L4: a PE binary renamed to .pdf must not be accepted."""
        r = await upload_client.post(
            "/api/v1/upload/", files={"file": ("evil.pdf", b"MZ\x90\x00\x03\x00", "application/pdf")}
        )
        assert r.status_code == 400

    async def test_oversized_file_rejected_while_reading(self, upload_client, monkeypatch):
        monkeypatch.setattr("app.api.upload.MAX_FILE_SIZE", 10)
        r = await upload_client.post("/api/v1/upload/", files={"file": ("a.txt", b"x" * 50, "text/plain")})
        assert r.status_code == 413

    async def test_unsupported_extension_rejected(self, upload_client):
        r = await upload_client.post("/api/v1/upload/", files={"file": ("a.exe", b"hello", "text/plain")})
        assert r.status_code == 400

    def test_signature_checks(self):
        assert _signature_ok("pdf", b"%PDF-1.7 ...")
        assert not _signature_ok("pdf", b"hello")
        assert _signature_ok("docx", b"PK\x03\x04rest")
        assert not _signature_ok("docx", b"%PDF-1.7")
        assert _signature_ok("txt", "plain text, العربية".encode())
        assert not _signature_ok("txt", b"abc\x00def")
        assert not _signature_ok("txt", b"\xff\xfe\x00bad")
        assert _signature_ok("txt", "\ufeffutf-8 with BOM".encode("utf-8"))
        assert _signature_ok("txt", "نص عربي من برنامج قديم".encode("cp1256"))

    def test_dead_download_helper_removed(self):
        import app.core.storage as storage

        assert not hasattr(storage, "get_download_url")


class TestCsvInjection:
    def test_formula_cells_are_neutralised(self):
        """L5: spreadsheet formulas in extracted text must not execute on export."""
        rows = [{"metric": '=HYPERLINK("http://x")', "value": "+1"}, {"metric": "@SUM(A1)", "value": "-2"}]
        out = export_csv(rows, ["metric", "value"])
        assert "'=HYPERLINK" in out
        assert "'+1" in out
        assert "'@SUM" in out
        assert "'-2" in out

    def test_normal_cells_unchanged(self):
        out = export_csv([{"metric": "revenue", "value": "42.5%"}], ["metric", "value"])
        assert "revenue,42.5%" in out


class TestIntelligenceHardening:
    async def test_recommendation_error_is_generic(self, as_user):
        """L7: internal exception text must not leak to the client."""
        client = as_user()
        with patch("app.api.intelligence.recommend_for_user", AsyncMock(side_effect=RuntimeError("secret sql"))):
            r = await client.get("/api/v1/intelligence/recommendations")
        assert r.status_code == 500
        assert "secret" not in r.text

    async def test_trends_error_is_generic(self, as_user):
        client = as_user()
        with patch("app.api.intelligence.detect_trends", AsyncMock(side_effect=RuntimeError("secret sql"))):
            r = await client.get("/api/v1/intelligence/trends")
        assert r.status_code == 500
        assert "secret" not in r.text

    async def test_trends_default_is_own_scope(self, as_user):
        """M2: the default must not expose other users' query trends."""
        client = as_user(user_id="u1")
        mock = AsyncMock(return_value={})
        with patch("app.api.intelligence.detect_trends", mock):
            r = await client.get("/api/v1/intelligence/trends")
        assert r.status_code == 200
        assert mock.call_args.kwargs["user_id"] == "u1"

    async def test_global_trends_forbidden_for_non_admin(self, as_user):
        client = as_user(user_id="u1", role="user")
        with patch("app.api.intelligence.detect_trends", AsyncMock(return_value={})) as mock:
            r = await client.get("/api/v1/intelligence/trends?scope=global")
        assert r.status_code == 403
        mock.assert_not_called()

    async def test_global_trends_allowed_for_admin(self, as_user):
        client = as_user(user_id="a1", role="admin")
        mock = AsyncMock(return_value={})
        with patch("app.api.intelligence.detect_trends", mock):
            r = await client.get("/api/v1/intelligence/trends?scope=global")
        assert r.status_code == 200
        assert mock.call_args.kwargs["user_id"] is None

    async def test_interaction_requires_existing_document(self, as_user):
        """L6: logging an interaction for a missing document is a 404."""
        client = as_user(db=FakeDB(scalar=None))
        with patch("app.api.intelligence.log_interaction", AsyncMock(return_value=True)) as log:
            r = await client.post(
                "/api/v1/intelligence/interactions", json={"document_id": "missing", "event_type": "click"}
            )
        assert r.status_code == 404
        log.assert_not_called()

    async def test_interaction_logged_for_existing_document(self, as_user):
        client = as_user(db=FakeDB(scalar="doc1"))
        with patch("app.api.intelligence.log_interaction", AsyncMock(return_value=True)):
            r = await client.post(
                "/api/v1/intelligence/interactions", json={"document_id": "doc1", "event_type": "click"}
            )
        assert r.status_code == 201
