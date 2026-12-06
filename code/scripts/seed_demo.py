#!/usr/bin/env python3
"""Seed the dev stack with a demo user row and the sample documents.

Run it inside the backend container (scripts/ is mounted at /app/scripts),
or from the repo root on the host:

    docker compose -f docker-compose.dev.yml exec backend python scripts/seed_demo.py
    python scripts/seed_demo.py [--url http://localhost:8000/api/v1]

Creates/uses:  demo@tagarer.ai (users row only — identity lives in the main
app), mints a JWT with the shared secret, uploads every file in
scripts/demo-docs/ and waits for indexing. Prints doc status at the end.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import httpx

# `app` lives in backend/ (repo checkout) or beside this script (backend container,
# where /app is the project root) — make both layouts importable.
for _root in (Path(__file__).resolve().parent.parent, Path(__file__).resolve().parent.parent / "backend"):
    if (_root / "app").is_dir():
        sys.path.insert(0, str(_root))
        break

BASE = "http://backend:8000/api/v1"
DEMO_EMAIL = "demo@tagarer.ai"
DEMO_USER_ID = "demo-user-tagarer"  # deterministic: JWT sub == users.id
DEMO_NAME = "Demo Analyst"
DEMO_DIR = Path(__file__).resolve().parent / "demo-docs"  # ships beside this script


def _wait_for_backend(client: httpx.Client, base: str, timeout: int = 90) -> None:
    """Wait until the backend /health endpoint responds.

    The health endpoint lives at the app root (no /api/v1 prefix).
    """
    from urllib.parse import urlsplit
    scheme, netloc = urlsplit(base)[:2]
    health_url = f"{scheme}://{netloc}/health"
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = client.get(health_url)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(3)
    raise RuntimeError(f"Backend not reachable at {base} within {timeout}s")


def _jwt_secret() -> str:
    """Shared secret from settings, or env fallback when run outside backend/."""
    try:
        from app.core.config import settings

        return settings.JWT_SECRET_KEY
    except ImportError:
        import os

        return os.environ.get("JWT_SECRET_KEY", "changeme-rotate-in-production")


def _mint_demo_token() -> str:
    """Mint a main-app-style JWT with the shared secret (no login endpoint anymore)."""
    from datetime import UTC, datetime, timedelta

    import jwt

    claims = {
        "sub": DEMO_USER_ID,
        "email": DEMO_EMAIL,
        "full_name": DEMO_NAME,
        "role": "user",
        "type": "access",
        "exp": datetime.now(UTC) + timedelta(hours=6),
    }
    return jwt.encode(claims, _jwt_secret(), algorithm="HS256")


def _ensure_user_row() -> None:
    """Create the demo row in users (FK target) — identity itself lives in the main app."""
    try:
        import asyncio

        from sqlalchemy import text as sql_text

        from app.core.database import async_session

        async def _insert():
            async with async_session() as session:
                await session.execute(
                    sql_text(
                        "INSERT INTO users (id, email, full_name, is_active, credit_balance) "
                        "VALUES (:id, :email, :full_name, TRUE, 100.0) "
                        "ON CONFLICT (email) DO NOTHING"
                    ),
                    {"id": DEMO_USER_ID, "email": DEMO_EMAIL, "full_name": DEMO_NAME},
                )
                await session.commit()

        asyncio.run(_insert())
    except Exception as exc:  # best-effort: row may exist, or no backend/DB access here
        print(f"⚠️  Could not ensure users row ({exc}); upload may fail without it")


def _upload(client: httpx.Client, base: str, token: str, path: str, filename: str) -> str:
    headers = {"Authorization": f"Bearer {token}"}
    with open(path, "rb") as f:
        r = client.post(f"{base}/upload/", headers=headers,
                        files={"file": (filename, f, "text/plain")})
    if r.status_code != 201:
        raise RuntimeError(f"Upload {filename} failed: {r.status_code} {r.text[:200]}")
    return r.json()["id"]


def _wait_indexed(client: httpx.Client, base: str, token: str, doc_ids, timeout: int = 300) -> dict:
    headers = {"Authorization": f"Bearer {token}"}
    statuses = {d: "pending" for d in doc_ids}
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"{base}/users/me/documents?skip=0&limit=50", headers=headers)
        if r.status_code == 200:
            for item in r.json().get("items", []):
                if item["id"] in statuses:
                    statuses[item["id"]] = item.get("status", "?")
        if all(s in ("indexed", "failed") for s in statuses.values()):
            break
        time.sleep(5)
    return statuses


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=BASE)
    args = parser.parse_args()
    base = args.url.rstrip("/")

    demo_dir = DEMO_DIR
    txt_files = sorted(p.name for p in demo_dir.glob("*.txt"))
    if not txt_files:
        print(f"No demo docs found in {demo_dir}")
        return 1

    with httpx.Client(timeout=30.0) as client:
        _wait_for_backend(client, base)
        _ensure_user_row()
        token = _mint_demo_token()
        print(f"✅ Demo user ready: {DEMO_EMAIL} (JWT minted via shared secret)")

        doc_ids = []
        for fname in txt_files:
            doc_id = _upload(client, base, token, str(demo_dir / fname), fname)
            doc_ids.append(doc_id)
            print(f"   Uploaded {fname} ({doc_id[:8]}…)")

        print("\n⏳ Waiting for indexing…")
        statuses = _wait_indexed(client, base, token, doc_ids)

    print("\n=== SEED COMPLETE ===")
    print(f"User id (JWT sub): {DEMO_USER_ID}")
    print("API docs: http://localhost:8000/docs")
    print("\nDocument status:")
    for d in doc_ids:
        print(f"  - {d[:8]}…: {statuses.get(d)}")
    failed = [d for d, s in statuses.items() if s != "indexed"]
    if failed:
        print("\n⚠️  Some documents did not finish indexing. Check the backend logs:")
        print("   docker compose -f docker-compose.dev.yml logs backend")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
