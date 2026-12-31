"""W1-A: billing must be committed independently of logging; chat/voice are charged.

DB, LLM and OpenAI are mocked (no live Postgres/Redis needed).
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.api.deps import get_current_user
from app.api.search import SearchResult
from app.core import credit_usage
from app.core.config import settings
from app.core.database import get_db
from app.core.query_log import log_query
from app.core.rate_limiter import limiter
from app.main import app


class _TrustedUser:
    id = "u1"
    email = "test@tagarer.ai"
    role = "user"
    workspace_id = None


def _tx(balance_after=9.0):
    tx = MagicMock()
    tx.balance_after = balance_after
    return tx


def _session_cm(session):
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=session)
    cm.__aexit__ = AsyncMock(return_value=False)
    return cm


@pytest.fixture
def api(monkeypatch):
    """ASGI client with auth + DB stubbed and rate limiting off."""
    from httpx import ASGITransport, AsyncClient

    monkeypatch.setattr(limiter, "enabled", False)
    db = AsyncMock()
    app.dependency_overrides[get_current_user] = lambda: _TrustedUser()
    app.dependency_overrides[get_db] = lambda: db
    transport = ASGITransport(app=app)
    yield AsyncClient(transport=transport, base_url="http://test"), db
    app.dependency_overrides.clear()


# --- credit_usage ----------------------------------------------------------


async def test_deduction_is_committed_by_billing_path():
    db = AsyncMock()
    with (
        patch.object(credit_usage, "check_usage_limits", new=AsyncMock(return_value={"allowed": True})),
        patch.object(credit_usage, "deduct_credits", new=AsyncMock(return_value=_tx())),
    ):
        ok, err, meta = await credit_usage.deduct_query_credits("u1", 0.5, db, action="search")
    assert ok and err is None
    db.commit.assert_awaited_once()
    assert meta["balance_after"] == 9.0


async def test_failed_deduction_is_not_committed():
    db = AsyncMock()
    with (
        patch.object(credit_usage, "check_usage_limits", new=AsyncMock(return_value={"allowed": True})),
        patch.object(credit_usage, "deduct_credits", new=AsyncMock(side_effect=ValueError("Insufficient credits"))),
    ):
        ok, _err, _ = await credit_usage.deduct_query_credits("u1", 5, db, action="qa")
    assert ok is False
    db.commit.assert_not_awaited()


async def test_idempotency_keys_are_unique_within_same_instant():
    db = AsyncMock()
    keys = []

    async def capture(**kwargs):
        keys.append(kwargs["idempotency_key"])
        return _tx()

    with (
        patch.object(credit_usage, "check_usage_limits", new=AsyncMock(return_value={"allowed": True})),
        patch.object(credit_usage, "deduct_credits", new=AsyncMock(side_effect=capture)),
    ):
        for _ in range(2):
            await credit_usage.deduct_query_credits("u1", 1.0, db, action="qa")
    assert len(keys) == 2 and keys[0] != keys[1]


def test_credit_usage_metric_has_no_user_id_label():
    from app.core.metrics import CREDIT_USAGE_COUNTER

    assert CREDIT_USAGE_COUNTER._labelnames == ("action",)


# --- query_log -------------------------------------------------------------


async def test_log_query_serializes_pydantic_sources():
    session = AsyncMock()
    rows = []
    session.add = MagicMock(side_effect=rows.append)
    with patch("app.core.query_log.async_session", return_value=_session_cm(session)):
        await log_query(
            user_id="u1",
            query_text="q",
            sources=[SearchResult(document_id="d1", chunk_index=0, text="t", score=0.5, snippet="s")],
        )
    assert len(rows) == 1
    assert '"document_id": "d1"' in rows[0].sources
    session.commit.assert_awaited_once()


async def test_log_query_never_raises_when_its_own_session_fails():
    with patch("app.core.query_log.async_session", side_effect=RuntimeError("db down")):
        await log_query(user_id="u1", query_text="q")  # must not raise


# --- search: billing survives logging failure ------------------------------

ROWS = [{"document_id": "d1", "chunk_index": 0, "text": "x", "score": 0.1, "language": "en"}]


async def test_search_is_billed_and_committed_even_if_logging_fails(api):
    client, db = api
    with (
        patch("app.api.search.hybrid_search", new=AsyncMock(return_value=ROWS)),
        patch("app.core.interactions.rerank_for_user", new=AsyncMock(return_value=ROWS)),
        patch.object(credit_usage, "check_usage_limits", new=AsyncMock(return_value={"allowed": True})),
        patch.object(credit_usage, "deduct_credits", new=AsyncMock(return_value=_tx())) as deduct,
        patch("app.core.query_log.async_session", side_effect=RuntimeError("log db down")),
    ):
        r = await client.get("/api/v1/search/", params={"q": "market share"})
    assert r.status_code == 200, r.text
    deduct.assert_awaited_once()
    assert deduct.await_args.kwargs["amount"] == settings.CREDIT_COST_PER_SEARCH
    db.commit.assert_awaited()


# --- chat: precheck, charge after success, scoped sessions -----------------


async def test_chat_denied_before_llm_when_cannot_pay(api):
    client, _ = api
    rag = AsyncMock()
    with (
        patch("app.api.chat.precheck_query_credits", new=AsyncMock(return_value="Insufficient credits")),
        patch("app.api.chat.rag_query", new=rag),
    ):
        r = await client.post("/api/v1/chat/ask", json={"message": "hello"})
    assert r.status_code == 402
    rag.assert_not_awaited()


async def test_chat_provider_failure_is_not_charged(api):
    from app.core.llm import LLMProviderError

    client, _ = api
    with (
        patch("app.api.chat.precheck_query_credits", new=AsyncMock(return_value=None)),
        patch("app.api.chat.rag_query", new=AsyncMock(side_effect=LLMProviderError("provider down"))),
        patch("app.api.chat.deduct_query_credits", new=AsyncMock()) as deduct,
    ):
        r = await client.post("/api/v1/chat/ask", json={"message": "لخص التقرير"})
    assert r.status_code == 502
    assert "لم يُخصم رصيدك" in r.json()["detail"]
    deduct.assert_not_awaited()


async def test_chat_charged_after_successful_answer(api):
    client, _ = api
    rag = AsyncMock(return_value={"answer": "hi", "sources": [], "all_contexts": [], "model": "m"})
    deduct = AsyncMock(return_value=(True, None, {"balance_after": 4.0}))
    with (
        patch("app.api.chat.precheck_query_credits", new=AsyncMock(return_value=None)),
        patch("app.api.chat.rag_query", new=rag),
        patch("app.api.chat.deduct_query_credits", new=deduct),
        patch("app.api.chat.get_history", return_value=[]),
        patch("app.api.chat.append_message"),
        patch("app.api.chat.log_query", new=AsyncMock()),
    ):
        r = await client.post("/api/v1/chat/ask", json={"message": "hello"})
    assert r.status_code == 200, r.text
    assert deduct.await_args.kwargs["cost"] == settings.CREDIT_COST_PER_CHAT
    assert deduct.await_args.kwargs["action"] == "chat"
    assert r.json()["balance_after"] == 4.0


async def test_chat_failed_answer_is_not_charged(api):
    client, _ = api
    from app.core.llm import LLMBusyError

    deduct = AsyncMock()
    with (
        patch("app.api.chat.precheck_query_credits", new=AsyncMock(return_value=None)),
        patch("app.api.chat.rag_query", new=AsyncMock(side_effect=LLMBusyError("busy"))),
        patch("app.api.chat.deduct_query_credits", new=deduct),
        patch("app.api.chat.get_history", return_value=[]),
    ):
        r = await client.post("/api/v1/chat/ask", json={"message": "hello"})
    assert r.status_code == 503
    assert r.headers["Retry-After"]
    deduct.assert_not_awaited()


async def test_chat_session_is_scoped_to_user(api):
    client, _ = api
    get_hist = MagicMock(return_value=[])
    with (
        patch("app.api.chat.precheck_query_credits", new=AsyncMock(return_value=None)),
        patch("app.api.chat.rag_query", new=AsyncMock(return_value={"answer": "a", "sources": []})),
        patch("app.api.chat.deduct_query_credits", new=AsyncMock(return_value=(True, None, {}))),
        patch("app.api.chat.get_history", new=get_hist),
        patch("app.api.chat.append_message"),
        patch("app.api.chat.log_query", new=AsyncMock()),
    ):
        await client.post("/api/v1/chat/ask", json={"message": "hi", "session_id": "victim-session"})
    assert get_hist.call_args.args[0] == "u1:victim-session"


# --- voice: precheck, charge after success ---------------------------------


def _audio():
    return {"file": ("a.webm", b"fake-audio", "audio/webm")}


def _upstream(response):
    """Stand-in for the httpx.AsyncClient used by voice.py (the test client is untouched)."""

    class _Upstream:
        calls = []

        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, *args, **kwargs):
            _Upstream.calls.append(args)
            return response

    return _Upstream


async def test_voice_denied_before_openai_when_cannot_pay(api, monkeypatch):
    client, _ = api
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "sk-test")
    upstream = _upstream(MagicMock(status_code=200))
    with (
        patch("app.api.voice.precheck_query_credits", new=AsyncMock(return_value="Insufficient credits")),
        patch("app.api.voice.httpx.AsyncClient", new=upstream),
    ):
        r = await client.post("/api/v1/voice/transcribe", files=_audio())
    assert r.status_code == 402
    assert upstream.calls == []  # OpenAI never called


async def test_voice_charged_after_successful_transcription(api, monkeypatch):
    client, _ = api
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "sk-test")
    resp = MagicMock(status_code=200)
    resp.json.return_value = {"text": " hello "}
    deduct = AsyncMock(return_value=(True, None, {}))
    with (
        patch("app.api.voice.precheck_query_credits", new=AsyncMock(return_value=None)),
        patch("app.api.voice.httpx.AsyncClient", new=_upstream(resp)),
        patch("app.api.voice.deduct_query_credits", new=deduct),
    ):
        r = await client.post("/api/v1/voice/transcribe", files=_audio())
    assert r.status_code == 200, r.text
    assert r.json() == {"text": "hello"}
    assert deduct.await_args.kwargs["cost"] == settings.CREDIT_COST_PER_TRANSCRIPTION
    assert deduct.await_args.kwargs["action"] == "transcription"


async def test_voice_upstream_failure_is_not_charged(api, monkeypatch):
    client, _ = api
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "sk-test")
    resp = MagicMock(status_code=500, text="boom")
    deduct = AsyncMock()
    with (
        patch("app.api.voice.precheck_query_credits", new=AsyncMock(return_value=None)),
        patch("app.api.voice.httpx.AsyncClient", new=_upstream(resp)),
        patch("app.api.voice.deduct_query_credits", new=deduct),
    ):
        r = await client.post("/api/v1/voice/transcribe", files=_audio())
    assert r.status_code == 502
    deduct.assert_not_awaited()


# --- replies that only ask which file is meant, or say it was not found ----


async def _summary_turn(own):
    from app.core import rag

    with (
        patch.object(rag, "find_own_documents", new=AsyncMock(return_value=own)),
        patch.object(rag, "find_documents_by_title", new=AsyncMock(return_value=own)),
        patch.object(rag.library, "report_ids", return_value=[]),
        patch.object(rag.library, "is_report", return_value=False),
        patch.object(rag, "get_document_chunks", new=AsyncMock(side_effect=lambda key, user_id: [{"text": key}])),
        patch.object(rag, "_summary_result",
                     new=AsyncMock(return_value={
                         "answer": "s", "all_contexts": [], "model": "m", "language": "ar", "usage": {},
                         "sources": [{"document_id": "a", "chunk_index": 0, "snippet": ""}]})),
    ):
        return await rag.rag_query("لخص قصة يوسف من ملفاتي", user_id="u1")


def _file(key):
    return {"document_id": key, "document_name": f"{key}.pdf", "document_title": "قصة يوسف",
            "status": "indexed", "language": "ar", "hits": 2}


@pytest.mark.parametrize("files, free", [([], True), (["a", "b"], True), (["a"], False)])
@pytest.mark.parametrize("route, module, body, price", [
    ("/api/v1/chat/ask", "chat", {"message": "x"}, "CREDIT_COST_PER_CHAT"),
    ("/api/v1/qa/ask", "qa", {"query": "سؤال"}, "CREDIT_COST_PER_QUERY"),
])
async def test_only_a_completed_summary_is_charged(api, files, free, route, module, body, price):
    client, _ = api
    result = await _summary_turn([_file(key) for key in files])
    deduct = AsyncMock(return_value=(True, None, {"balance_after": 4.0}))
    log = AsyncMock()
    with (
        patch("app.api.chat.precheck_query_credits", new=AsyncMock(return_value=None)),
        patch("app.api.chat.get_history", return_value=[]),
        patch("app.api.chat.append_message"),
        patch("app.api.qa.precheck_query_credits", new=AsyncMock(return_value=None)),
        patch("app.api.qa.generate_embedding", return_value=[0.1]),
        patch("app.api.qa.get_cached", return_value=None),
        patch("app.api.qa.set_cached"),
        patch(f"app.api.{module}.rag_query", new=AsyncMock(return_value=result)),
        patch(f"app.api.{module}.deduct_query_credits", new=deduct),
        patch(f"app.api.{module}.log_query", new=log),
        patch.object(credit_usage, "get_balance", new=AsyncMock(return_value=5.0)),
    ):
        r = await client.post(route, json=body)
    assert r.status_code == 200, r.text
    expected = 0 if free else getattr(settings, price)
    assert deduct.await_count == (0 if free else 1)
    assert r.json()["credit_cost"] == log.await_args.kwargs["cost"] == expected
    assert r.json()["balance_after"] == (5.0 if free else 4.0)
    assert "_free" not in r.json()
