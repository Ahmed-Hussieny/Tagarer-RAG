import os

# ENVIRONMENT now defaults to "production" (fail closed). Tests run as "test"
# unless the caller already set it; setdefault keeps an explicit override working.
os.environ.setdefault("ENVIRONMENT", "test")

import asyncio
from collections.abc import AsyncGenerator

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import settings
from app.core.database import Base


@pytest.fixture(scope="session")
def event_loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="session")
async def engine():
    test_db_url = settings.DATABASE_URL.replace("/tagarer", "/tagarer_test")
    engine = create_async_engine(test_db_url, echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest.fixture
async def db(engine) -> AsyncGenerator[AsyncSession, None]:
    session = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)()
    try:
        yield session
    finally:
        await session.rollback()
        await session.close()


@pytest.fixture
async def client():
    from httpx import ASGITransport, AsyncClient

    from app.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.fixture
async def auth_headers(db):
    """Mint a main-app-style JWT (shared secret) + matching DB row for FKs."""
    import uuid
    from datetime import UTC, datetime, timedelta

    import jwt

    from app.core.database import async_session
    from app.models.user import User

    user_id = str(uuid.uuid4())
    user = User(id=user_id, email="test@tagarer.ai", full_name="Test User", credit_balance=100.0)
    async with async_session() as session:
        session.add(user)
        await session.commit()

    token = jwt.encode(
        {
            "sub": user_id,
            "email": "test@tagarer.ai",
            "role": "user",
            "type": "access",
            "exp": datetime.now(UTC) + timedelta(hours=1),
        },
        settings.JWT_SECRET_KEY,
        algorithm=settings.JWT_ALGORITHM,
    )
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(autouse=True)
def isolated_txt_library(tmp_path, monkeypatch):
    """Tests must never read or mutate the server's report library."""
    from app.core import library_store, report_library

    path = tmp_path / "library" / "reports.sqlite"
    monkeypatch.setattr(report_library, "DEFAULT", path)
    monkeypatch.setattr(library_store, "DEFAULT", path)
