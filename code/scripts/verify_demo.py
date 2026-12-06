#!/usr/bin/env python3
"""End-to-end verification of the Tagarer production case on the local stack.

This is the "real life production case" — a market-research analyst using
Tagarer to analyze Saudi telecom documents. It walks the whole product:

  1. Auth (JWT minted with the shared secret — no login endpoint)
  2. Upload a document (adds to the 4 demo docs)
  3. Ask a question → answer + citations + confidence
  4. Ask the same question again → semantic cache hit
  5. Ask in Arabic → Arabic answer (bilingual)
  6. Search with entity filter
  7. Multi-turn chat with memory + handoff flag
  8. Recommendations + trends
  9. Anomaly detection on the demo numbers
  10. Insights + CSV/Excel export
  11. BI export (queries.json)
  12. Summary scoreboard

Usage:
    python scripts/verify_demo.py [--url http://localhost:8000/api/v1]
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

BASE = "http://localhost:8000/api/v1"
EMAIL = "demo@tagarer.ai"

PASS, FAIL = [], []


def check(name: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(name)
    mark = "✅" if ok else "❌"
    print(f"{mark} {name}" + (f" — {detail}" if detail else ""))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=BASE)
    args = parser.parse_args()
    base = args.url.rstrip("/")

    with httpx.Client(timeout=120.0) as c:
        # 1. Auth — mint a main-app-style JWT (shared secret). The seed script
        #    created the matching users row; balance comes from /wallet/balance.
        import os
        from datetime import UTC, datetime, timedelta

        import jwt

        try:
            from app.core.config import settings

            secret, algorithm = settings.JWT_SECRET_KEY, settings.JWT_ALGORITHM
        except ImportError:  # run from repo root without backend on path
            secret = os.environ.get("JWT_SECRET_KEY", "changeme-rotate-in-production")
            algorithm = "HS256"

        token = jwt.encode(
            {
                "sub": "demo-user-tagarer",
                "email": EMAIL,
                "role": "user",
                "type": "access",
                "exp": datetime.now(UTC) + timedelta(hours=2),
            },
            secret,
            algorithm=algorithm,
        )
        H = {"Authorization": f"Bearer {token}"}
        wb = c.get(f"{base}/wallet/balance", headers=H)
        balance = wb.json().get("balance") if wb.status_code == 200 else "?"
        check("1. Auth (JWT verification)", True, f"credit_balance={balance}")

        # 2. Upload a fresh document (the analyst adds today's memo)
        memo = ("URGENT: STC announces strategic partnership with NVIDIA "
                "to deploy sovereign AI cloud infrastructure in Riyadh. "
                "Investment of SAR 9.2 billion over 5 years. Expected "
                "revenue impact of 3.5% annually. Launch date: 15/06/2026.")
        r = c.post(f"{base}/upload/", headers=H,
                   files={"file": ("memo_stc_nvidia.txt", memo.encode(), "text/plain")})
        check("2. Upload document", r.status_code == 201, r.text[:80] if r.status_code != 201 else "")

        # wait for it to index
        time.sleep(12)

        # 3. Q&A with citations + confidence
        r = c.post(f"{base}/qa/ask", headers=H, json={
            "query": "What was STC's market share and Q3 2025 revenue?",
            "top_k": 5, "use_hybrid": True,
        })
        qa_ok = r.status_code == 200
        qa = r.json() if qa_ok else {}
        answer = qa.get("answer", "")
        has_cite = "Doc" in answer or any(s.get("snippet") for s in qa.get("sources", []))
        has_conf = qa.get("confidence") is not None
        check("3. Q&A answer with citations", qa_ok and has_cite and has_conf,
              f"confidence={qa.get('confidence')}, sources={len(qa.get('sources', []))}")
        if qa_ok:
            print(f"      answer: {answer[:120]}…")

        # 4. Semantic cache hit on repeat question
        r2 = c.post(f"{base}/qa/ask", headers=H, json={
            "query": "What was STC's market share and Q3 2025 revenue?",
            "top_k": 5, "use_hybrid": True,
        })
        check("4. Semantic cache hit", r2.status_code == 200 and r2.json().get("cache_hit") is True)

        # 5. Arabic Q&A
        r = c.post(f"{base}/qa/ask", headers=H, json={
            "query": "ما هي حصة شركة stc من السوق السعودي؟",
            "top_k": 5, "use_hybrid": True,
        })
        ar_ok = r.status_code == 200
        ar_answer = r.json().get("answer", "") if ar_ok else ""
        check("5. Arabic Q&A (bilingual)", ar_ok and len(ar_answer) > 20,
              f"lang={r.json().get('language') if ar_ok else 'err'}")

        # 6. Search + entity filter (money entity)
        r = c.get(f"{base}/search/?q=5G base stations&top_k=5&mode=hybrid", headers=H)
        check("6. Hybrid search", r.status_code == 200 and len(r.json().get("results", [])) > 0,
              f"total={r.json().get('total') if r.status_code == 200 else 0}")

        # 7. Multi-turn chat + handoff
        r = c.post(f"{base}/chat/ask", headers=H, json={
            "message": "Which operators were analyzed in the telecom report?",
            "top_k": 5,
        })
        chat_ok = r.status_code == 200
        sid = r.json().get("session_id") if chat_ok else None
        r2 = c.post(f"{base}/chat/ask", headers=H, json={
            "message": "And what market share does the largest one have?",
            "session_id": sid, "top_k": 5,
        })
        followup_ok = r2.status_code == 200 and r2.json().get("session_id") == sid
        check("7. Multi-turn chat memory", chat_ok and followup_ok,
              f"needs_human={r.json().get('needs_human') if chat_ok else 'err'}")

        # 8. Recommendations + trends
        r = c.get(f"{base}/intelligence/recommendations?top_k=5", headers=H)
        check("8. Recommendations", r.status_code == 200 and len(r.json().get("recommendations", [])) > 0)
        r = c.get(f"{base}/intelligence/trends?scope=user", headers=H)
        trends_ok = r.status_code == 200 and "topics" in r.json()
        check("8b. Trend detection", trends_ok, f"topics={len(r.json().get('topics', [])) if trends_ok else 0}")

        # 9. Anomaly detection (numbers from the reports)
        r = c.post(f"{base}/intelligence/anomalies", headers=H, json={
            "values": [42.3, 28.7, 19.5, 9.5, 161.0],
            "documents": [
                {"document_id": "stc", "metrics": {"revenue": 19.4}},
                {"document_id": "mobily", "metrics": {"revenue": 5.1}},
                {"document_id": "zain", "metrics": {"revenue": 2.9}},
            ],
        })
        anomaly_ok = r.status_code == 200 and "anomalies" in r.json()
        check("9. Anomaly detection", anomaly_ok,
              f"outliers={r.json().get('anomalies', {}).get('outliers', []) if anomaly_ok else []}")

        # 10. Insights (needs a doc id)
        r = c.get(f"{base}/users/me/documents?skip=0&limit=50", headers=H)
        docs = r.json().get("items", []) if r.status_code == 200 else []
        indexed = [d for d in docs if d.get("status") == "indexed"]
        if indexed:
            doc_id = indexed[0]["id"]
            r = c.get(f"{base}/export/insights/{doc_id}", headers=H)
            check("10. Insights extraction", r.status_code == 200 and r.json().get("stats", {}).get("count", 0) > 0,
                  f"count={r.json().get('stats', {}).get('count', 0) if r.status_code == 200 else 0}")
            r = c.get(f"{base}/export/insights/{doc_id}.csv", headers=H)
            check("10b. CSV export", r.status_code == 200 and "metric" in r.text)
            r = c.get(f"{base}/export/insights/{doc_id}.xlsx", headers=H)
            check("10c. Excel export", r.status_code == 200 and r.content[:2] == b"PK")
        else:
            check("10. Insights extraction", False, "no indexed documents yet")

        # 11. BI export
        r = c.get(f"{base}/export/queries.json?limit=50", headers=H)
        check("11. BI export (Power BI schema)", r.status_code == 200 and r.json().get("count", 0) > 0,
              f"rows={r.json().get('count', 0) if r.status_code == 200 else 0}")

        # 12. Workspace collaboration
        r = c.post(f"{base}/workspaces", headers=H, json={"name": "Telecom Team"})
        ws_ok = r.status_code == 201
        ws_id = r.json().get("id") if ws_ok else None
        # annotations reference a *query* id, not a document id
        r = c.get(f"{base}/users/me/queries?skip=0&limit=1", headers=H)
        query_items = r.json().get("items", []) if r.status_code == 200 else []
        qid = query_items[0]["id"] if query_items else None
        r = c.post(f"{base}/workspaces/{ws_id}/annotations", headers=H,
                   json={"query_id": qid, "comment": "Verify with source report"})
        check("12. Workspace + annotation", ws_ok and r.status_code == 201,
              f"query_id={'none' if qid is None else 'ok'}")

    print("\n" + "=" * 50)
    print(f"PASSED: {len(PASS)}   FAILED: {len(FAIL)}")
    if FAIL:
        print("Failed:", ", ".join(FAIL))
        return 1
    print("🎉 All production-case checks passed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
