"""Query schemas — user query history response."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel


class QueryResponse(BaseModel):
    """A single query record from the user's history."""

    id: str
    query_text: str
    response_text: str | None = None
    language: str = "en"
    tokens_used: int | None = None
    credit_cost: float | None = None
    created_at: datetime
