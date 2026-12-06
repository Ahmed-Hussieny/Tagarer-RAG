#!/usr/bin/env python3
"""Seed a synthetic corpus of N documents through the real upload path.

Used for load/stress runs: the demo seed (4 docs) is too small to exercise
pgvector HNSW, the FTS leg, or indexing throughput.

    python scripts/seed_corpus.py --count 200 --url http://backend:8000/api/v1

Documents are deterministic (same --count + --seed → same corpus) and mixed
EN/AR, sized ~1-4 KB so chunking produces several chunks each. Uploads go
through `POST /upload/`, so parsing → chunking → embedding → pgvector all run.

Prints indexing throughput and final chunk counts.
"""

from __future__ import annotations

import argparse
import random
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
DEMO_USER_ID = "demo-user-tagarer"
DEMO_EMAIL = "demo@tagarer.ai"

EN_TEMPLATE = """\
{company} — {sector} Market Review ({year})

Executive summary
{company} reported total revenue of SAR {revenue} billion in {year}, {growth}% \
versus the prior year. Operating margin was {margin}%, and the company holds a \
market share of {share}% in the {sector} segment. Capital expenditure reached \
SAR {capex} billion, focused on network expansion and data-centre capacity.

Financial highlights
- Revenue: SAR {revenue} billion ({growth}% YoY)
- EBITDA margin: {margin}%
- Net debt: SAR {debt} billion
- Subscribers: {subs} million ({subs_growth}% YoY)
- ARPU: SAR {arpu}

Operations
{company} operates {sites} sites and serves {subs} million subscribers. \
Management guided for mid-single-digit revenue growth and stable margins, with \
risk concentrated in competitive pricing and regulatory spectrum fees.

Strategy
Priorities for {year} are 5G coverage expansion, enterprise and cloud services, \
and cost discipline. The board approved a dividend of SAR {dividend} per share.

Outlook
{company} expects the {sector} segment to grow at {growth}% with continued \
investment in fibre and AI-driven network optimisation.
"""

AR_TEMPLATE = """\
{company} — تقرير {sector} لعام {year}

الملخص التنفيذي
سجلت {company} إيرادات إجمالية بلغت {revenue} مليار ريال سعودي في عام {year}، \
بنمو قدره {growth}% مقارنة بالعام السابق. بلغ هامش الربح التشغيلي {margin}%، \
وتبلغ حصة الشركة في السوق {share}% في قطاع {sector}. وبلغت النفقات الرأسمالية \
{capex} مليار ريال موجهة لتوسيع الشبكة ومراكز البيانات.

أبرز النتائج المالية
- الإيرادات: {revenue} مليار ريال
- هامش الأرباح قبل الفوائد والضرائب: {margin}%
- صافي الدين: {debt} مليار ريال
- عدد المشتركين: {subs} مليون
- متوسط الإيراد لكل مشترك: {arpu} ريال

العمليات
تدير {company} عدداً من المواقع وتخدم {subs} مليون مشترك. وتتوقع الإدارة نمواً \
متوسطاً في الإيرادات مع استقرار الهوامش، مع مخاطر تتعلق بالمنافسة السعرية \
ورسوم الطيف الترددي.

التوقعات
تتوقع الشركة نمو قطاع {sector} بنسبة {growth}% مع استمرار الاستثمار في الألياف \
البصرية وتحسين الشبكات بالذكاء الاصطناعي.
"""

COMPANIES = [
    "STC Group", "Mobily", "Zain KSA", "Salam Telecom", "Virgin Mobile KSA",
    "Go Telecom", "Integrated Telecom", "Etihad Atheeb", "Red Sea Telecom",
    "Almarai", "SABIC", "Aramco Digital", "Saudi National Bank", "Riyad Bank",
    "ACWA Power", "Maaden", "Saudi Electricity", "NEOM Tech", "Tawuniya",
]
SECTORS = ["telecommunications", "banking", "energy", "retail", "healthcare", "logistics"]


def _mint_token() -> str:
    try:
        from app.core.config import settings

        secret, algorithm = settings.JWT_SECRET_KEY, settings.JWT_ALGORITHM
    except ImportError:  # run outside backend/
        import os

        secret = os.environ.get("JWT_SECRET_KEY", "changeme-rotate-in-production")
        algorithm = os.environ.get("JWT_ALGORITHM", "HS256")

    from datetime import UTC, datetime, timedelta

    import jwt

    return jwt.encode(
        {
            "sub": DEMO_USER_ID,
            "email": DEMO_EMAIL,
            "role": "user",
            "type": "access",
            "exp": datetime.now(UTC) + timedelta(hours=6),
        },
        secret,
        algorithm=algorithm,
    )


def _render(index: int, rng: random.Random) -> tuple[str, str]:
    """Return (filename, text) for document #index."""
    company = COMPANIES[index % len(COMPANIES)]
    arabic = index % 3 == 0
    fields = {
        "company": f"{company} {index // len(COMPANIES) + 1}" if index >= len(COMPANIES) else company,
        "sector": "الاتصالات" if arabic else rng.choice(SECTORS),
        "year": rng.choice([2023, 2024, 2025]),
        "revenue": round(rng.uniform(2.0, 180.0), 1),
        "growth": round(rng.uniform(-4.0, 18.0), 1),
        "margin": round(rng.uniform(8.0, 48.0), 1),
        "share": round(rng.uniform(3.0, 62.0), 1),
        "capex": round(rng.uniform(0.4, 22.0), 1),
        "debt": round(rng.uniform(0.0, 60.0), 1),
        "subs": round(rng.uniform(0.5, 42.0), 1),
        "subs_growth": round(rng.uniform(-6.0, 14.0), 1),
        "arpu": round(rng.uniform(12.0, 120.0), 1),
        "sites": rng.randint(40, 9000),
        "dividend": round(rng.uniform(0.1, 3.5), 2),
    }
    template = AR_TEMPLATE if arabic else EN_TEMPLATE
    return f"corpus_{index:04d}.txt", template.format(**fields)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=BASE)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()

    base = args.url.rstrip("/")
    rng = random.Random(args.seed)
    token = _mint_token()
    headers = {"Authorization": f"Bearer {token}"}

    # Wait for the API to be up
    for _ in range(30):
        try:
            if httpx.get(base.split("/api")[0] + "/health", timeout=5).status_code == 200:
                break
        except Exception:
            pass
        time.sleep(3)

    docs = [_render(i, rng) for i in range(args.count)]
    print(f"Uploading {len(docs)} documents (concurrency={args.concurrency})…")

    started = time.time()
    ok, failed = 0, 0
    doc_ids: list[str] = []
    with httpx.Client(timeout=120.0) as client:
        for i in range(0, len(docs), args.concurrency):
            batch = docs[i : i + args.concurrency]
            for filename, text in batch:
                resp = client.post(
                    f"{base}/upload/",
                    headers=headers,
                    files={"file": (filename, text.encode(), "text/plain")},
                )
                if resp.status_code == 201:
                    ok += 1
                    doc_ids.append(resp.json()["id"])
                else:
                    failed += 1
                    if failed <= 3:
                        print(f"  ✗ {filename}: {resp.status_code} {resp.text[:120]}")
    upload_elapsed = time.time() - started
    print(f"Uploaded {ok} ok / {failed} failed in {upload_elapsed:.1f}s "
          f"({ok / max(upload_elapsed, 1e-9):.1f} docs/s)")

    # Indexing runs as a BackgroundTask in the API process — poll until drained.
    # NOTE: /users/me/documents caps page size at 100 (le=100), so paginate.
    print("Waiting for indexing…")
    deadline = time.time() + 7200
    pending = set(doc_ids)
    while pending and time.time() < deadline:
        with httpx.Client(timeout=60.0) as client:
            skip = 0
            while True:
                resp = client.get(
                    f"{base}/users/me/documents?skip={skip}&limit=100", headers=headers
                )
                if resp.status_code != 200:
                    print(f"  poll failed: {resp.status_code} {resp.text[:120]}", flush=True)
                    break
                body = resp.json()
                items = body.get("items", [])
                for item in items:
                    if item["id"] in pending and item.get("status") in ("indexed", "failed"):
                        pending.discard(item["id"])
                skip += len(items)
                if not items or skip >= body.get("total", 0):
                    break
        if pending:
            print(f"  … {len(pending)} still indexing", flush=True)
            time.sleep(20)

    total_elapsed = time.time() - started
    print(f"\nDone: {ok - len(pending)} indexed, {failed} upload failures, "
          f"{len(pending)} unfinished, {total_elapsed:.1f}s total")

    # Chunk counts (needs DB access — best effort)
    try:
        import asyncio

        from sqlalchemy import text as sql_text

        from app.core.database import async_session

        async def counts():
            async with async_session() as session:
                rows = (
                    await session.execute(
                        sql_text(
                            "SELECT count(*) AS chunks, count(embedding) AS embedded, "
                            "count(DISTINCT document_id) AS docs FROM document_chunks"
                        )
                    )
                ).one()
            return rows

        chunks, embedded, docs_with = asyncio.run(counts())
        print(f"Corpus now: {chunks} chunks across {docs_with} documents "
              f"({embedded} with embeddings)")
    except Exception as exc:  # best effort
        print(f"(chunk counts unavailable: {exc})")

    return 0 if not pending else 1


if __name__ == "__main__":
    sys.exit(main())
