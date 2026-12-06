"""Regression guard for the /search route contract.

The unit suite passed while `/search` returned 500 on every call: the pgvector
refactor made `hybrid_search`/`search_documents` async and this route was left
calling them without `await`. A route-level test is the only thing that catches
that class of bug.
"""

from unittest.mock import AsyncMock, patch

import pytest

from app.api.deps import get_current_user
from app.core.database import get_db
from app.main import app


class _TrustedUser:
    """Stand-in for the JWT-derived principal."""

    id = "u1"
    email = "test@tagarer.ai"
    role = "user"
    workspace_id = None


ROWS = [
    {
        "document_id": "d1",
        "chunk_index": 0,
        "text": "STC holds 42.3% of the Saudi telecom market.",
        "score": 0.031,
        "retrieval_score": 0.82,
        "language": "en",
    }
]


@pytest.fixture
def trusted_client(client):
    """ASGI client with auth + DB deps stubbed (no live Postgres needed)."""
    app.dependency_overrides[get_current_user] = lambda: _TrustedUser()
    app.dependency_overrides[get_db] = lambda: AsyncMock()
    yield client
    app.dependency_overrides.clear()


@pytest.mark.parametrize("mode", ["hybrid", "simple"])
async def test_search_awaits_retrieval_and_returns_results(trusted_client, mode):
    fn = "app.api.search.hybrid_search" if mode == "hybrid" else "app.api.search.search_documents"
    with (
        patch(fn, new=AsyncMock(return_value=ROWS)),
        patch("app.api.search.generate_snippet", return_value="STC holds 42.3%…"),
        patch("app.core.interactions.rerank_for_user", new=AsyncMock(return_value=ROWS)),
        patch(
            "app.api.search.deduct_query_credits",
            new=AsyncMock(return_value=(True, None, {"balance_after": 99.0})),
        ),
        patch("app.api.search.log_query", new=AsyncMock()),
    ):
        r = await trusted_client.get("/api/v1/search/", params={"q": "STC market share", "mode": mode})

    assert r.status_code == 200, r.text
    body = r.json()
    assert body["total"] == 1
    assert body["results"][0]["snippet"]
