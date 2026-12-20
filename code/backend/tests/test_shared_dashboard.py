"""Exercise dashboard filtering independently of external model and storage services."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.api.deps import ClaimsUser
from app.api.users import shared_dashboard
from app.models.document import Document, DocumentStatus
from app.models.query import Query
from app.models.user import User


@pytest.mark.asyncio
async def test_customer_cannot_read_dashboard():
    with pytest.raises(HTTPException) as exc:
        await shared_dashboard(None, ClaimsUser(id="client"), 0, 15, "")
    assert exc.value.status_code == 403


@pytest.mark.asyncio
async def test_only_public_metadata_and_aggregate_usage():
    engine = create_engine("sqlite://")
    for model in (User, Document, Query):
        model.__table__.create(engine)
    with Session(engine) as session:
        for owner, name, shared, state in [
            ("admin", "التقرير الأول.txt", True, DocumentStatus.INDEXED),
            ("importer", "التقرير الثاني.txt", True, DocumentStatus.PROCESSING),
            ("client", "خاص.txt", False, DocumentStatus.FAILED),
        ]:
            session.add(Document(
                user_id=owner, filename=name, original_filename=name, s3_key=name,
                file_type="txt", file_size=10, is_shared=shared, status=state,
            ))
        session.add(Query(user_id="client", query_text="private question", cost=1.5))
        session.commit()
        db = SimpleNamespace(execute=AsyncMock(side_effect=session.execute),
                             scalar=AsyncMock(side_effect=session.scalar))
        user = ClaimsUser(id="admin", role="admin")
        data = await shared_dashboard(db, user, 0, 15, "الثاني")
        assert data["total"] == 1 and data["shared"] == 2
        assert data["pending"] == data["indexed"] == 1
        assert data["failed"] == 0 and data["items"][0]["owned"] is False
        assert data["queries"] == 1 and data["credits"] == 1.5
        assert "private question" not in str(data)
        assert (await shared_dashboard(db, user, 0, 15, "خاص"))["total"] == 0
        assert (await shared_dashboard(db, user, 0, 15, "%"))["total"] == 0
