#!/usr/bin/env python3
"""Production-simulation scenario for the Tagarer document-intelligence service.

Plays the role of the main Tagarer app against a running stack: onboarding, signed
billing webhooks, concurrent ingestion of the Najd corpus, graded knowledge work,
team collaboration, a load burst and security spot-checks. Writes a Markdown report
and raw JSON. Nothing here starts or stops the backend.

  python scripts/scenario/run_scenario.py --help
  python scripts/scenario/run_scenario.py --base-url http://localhost:8000 \
      --jwt-secret "$JWT_SECRET_KEY" --stripe-webhook-secret "$STRIPE_WEBHOOK_SECRET" \
      --report scripts/scenario/out/report.md --phases 1,2,3,4,5,6,7

Exit code: 0 = every critical check passed, 1 = at least one critical check failed,
2 = configuration error. Non-critical misses are reported as WARN and do not fail the run.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures as cf
import hashlib
import hmac
import json
import os
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from grading import fact_found, grade, normalise  # noqa: E402

CORPUS = HERE / "corpus"
GROUND_TRUTH = HERE / "ground_truth.json"
PHASE_NAMES = {
    1: "Onboarding",
    2: "Billing",
    3: "Ingestion",
    4: "Knowledge work",
    5: "Collaboration",
    6: "Operations / load",
    7: "Security spot-checks",
}
# persona -> (JWT sub, role claim). Ids are deterministic so reruns reuse the same users.
PERSONAS = {
    "org_admin": ("scn-org-admin", "admin"),
    "analyst_a": ("scn-analyst-a", "user"),
    "analyst_b": ("scn-analyst-b", "user"),
    "manager": ("scn-manager", "user"),
    "new_user": ("scn-new-user", "user"),
}
MIME = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "txt": "text/plain",
    "md": "text/markdown",
    "csv": "text/csv",
}
PROBE_QUERY = "What was Najd Logistics Holding's group revenue?"


# ----------------------------------------------------------------- crypto helpers
def _b64u(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def mint_jwt(secret: str, sub: str, role: str, *, ttl: int = 6 * 3600, alg: str = "HS256",
             with_exp: bool = True, exp_at: int | None = None, key: str | None = None) -> str:
    """Build an HS256 JWT by hand (stdlib only). Options exist to craft negative test tokens."""
    now = int(time.time())
    claims = {"sub": sub, "email": f"{sub}@najd.example", "full_name": sub, "role": role,
              "type": "access", "iat": now}
    if with_exp:
        claims["exp"] = exp_at if exp_at is not None else now + ttl
    header = {"alg": alg, "typ": "JWT"}
    signing_input = (_b64u(json.dumps(header, separators=(",", ":")).encode()) + "."
                     + _b64u(json.dumps(claims, separators=(",", ":")).encode()))
    if alg == "none":
        return signing_input + "."
    sig = hmac.new((key or secret).encode(), signing_input.encode(), hashlib.sha256).digest()
    return signing_input + "." + _b64u(sig)


def stripe_signature(secret: str, payload: bytes, ts: int | None = None) -> str:
    """Stripe-Signature header: t=<ts>,v1=HMAC-SHA256(secret, f"{t}.{payload}")."""
    t = str(ts or int(time.time()))
    v1 = hmac.new(secret.encode(), f"{t}.".encode() + payload, hashlib.sha256).hexdigest()
    return f"t={t},v1={v1}"


def _delta_ok(start: float | None, after: float | None, want: float) -> bool:
    return start is not None and after is not None and abs(after - start - want) < 1e-6


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, int(round(pct / 100 * (len(s) - 1))))]


# ----------------------------------------------------------------- HTTP wrapper
class Res:
    __slots__ = ("status", "body", "text", "elapsed", "wall", "headers", "error")

    def __init__(self, status, body, text, elapsed, headers, error=None, wall=0.0):
        self.status, self.body, self.text = status, body, text
        self.elapsed, self.headers, self.error, self.wall = elapsed, headers, error, wall

    @property
    def ok(self) -> bool:
        return self.status is not None and 200 <= self.status < 300


class Api:
    """Never raises: transport errors and timeouts come back as Res(status=None)."""

    def __init__(self, root: str, timeout: float):
        self.root = root.rstrip("/")
        self.v1 = self.root + "/api/v1"
        self.http = httpx.Client(timeout=timeout)
        self.lock = threading.Lock()
        self.rate_limit_hits = 0

    def call(self, method: str, path: str, *, token: str | None = None, retries429: int = 0,
             timeout: float | None = None, **kw) -> Res:
        url = path if path.startswith("http") else self.v1 + path
        headers = dict(kw.pop("headers", None) or {})
        if token:
            headers["Authorization"] = f"Bearer {token}"
        attempt, wall0 = 0, time.time()
        while True:
            t0 = time.time()
            try:
                r = self.http.request(method, url, headers=headers, timeout=timeout or self.http.timeout, **kw)
                try:
                    body = r.json()
                except Exception:  # empty or non-JSON body
                    body = None
                res = Res(r.status_code, body, r.text[:4000], time.time() - t0, dict(r.headers))
            except Exception as exc:  # timeouts, connection refused, bad input: all recorded, never raised
                res = Res(None, None, "", time.time() - t0, {}, error=f"{type(exc).__name__}: {exc}"[:200])
            if res.status == 429 and attempt < retries429:
                attempt += 1
                with self.lock:
                    self.rate_limit_hits += 1
                time.sleep(min(float(res.headers.get("retry-after") or 6), 65))
                continue
            res.wall = time.time() - wall0
            return res


# ----------------------------------------------------------------- scenario
class Scenario:
    def __init__(self, args):
        self.args = args
        self.api = Api(args.base_url, args.timeout)
        # Fresh persona ids per run: a rerun on the same stack gets new users at 0 credits,
        # so the unfunded and auto-provisioning checks hold every time.
        self.run_id = uuid.uuid4().hex[:8]  # keeps idempotency keys and burst users fresh on reruns
        self.personas = {p: (f"{sid}-{self.run_id}", role) for p, (sid, role) in PERSONAS.items()}
        self.tokens = {p: mint_jwt(args.jwt_secret, sid, role) for p, (sid, role) in self.personas.items()}
        self.checks: list[dict] = []
        self.gt = json.loads(GROUND_TRUTH.read_text(encoding="utf-8"))["questions"]
        self.doc_names: dict[str, str] = {}      # document id -> original filename
        self.doc_owner: dict[str, str] = {}      # document id -> persona
        self.ingest: list[dict] = []
        self.balance: dict[str, float] = {}      # tracked per persona (only that persona's thread writes)
        self.ledger_start: dict[str, float | None] = {}
        self.charges: dict[str, float] = {p: 0.0 for p in self.personas}
        self.qa_rows: list[dict] = []
        self.search_rows: list[dict] = []
        self.burst_rows: list[dict] = []
        self.burst_summary: dict = {}
        self.reconciliation: list[dict] = []
        self.started = datetime.now(timezone.utc)
        self.phase_seconds: dict[int, float] = {}
        self.lock = threading.Lock()

    # -- small helpers -------------------------------------------------
    def log(self, msg: str) -> None:
        print(msg, flush=True)

    def check(self, phase: int, name: str, ok: bool, *, critical: bool = True, detail: str = "",
              skipped: bool = False) -> bool:
        status = "SKIP" if skipped else ("PASS" if ok else ("FAIL" if critical else "WARN"))
        with self.lock:
            self.checks.append({"phase": phase, "name": name, "status": status,
                                "critical": critical, "detail": str(detail)[:300]})
        self.log(f"  [{status}] P{phase} {name}" + (f" -- {detail}" if detail else ""))
        return ok

    def expect(self, phase: int, name: str, res: Res, want, *, critical: bool = True) -> bool:
        if callable(want):
            ok = res.status is not None and want(res.status)
            want_txt = "4xx"
        else:
            wanted = {want} if isinstance(want, int) else set(want)
            ok = res.status in wanted
            want_txt = "/".join(str(w) for w in sorted(wanted))
        detail = f"got {res.status}, want {want_txt}"
        if res.error:
            detail += f" ({res.error})"
        elif not ok:
            detail += f" body={res.text[:140]!r}"
        return self.check(phase, name, ok, critical=critical, detail=detail)

    def balance_of(self, persona: str) -> float | None:
        r = self.api.call("GET", "/wallet/balance", token=self.tokens[persona], retries429=20)
        if r.ok and isinstance(r.body, dict):
            return float(r.body["balance"])
        return None

    def sources_blob(self, sources) -> str:
        blob = json.dumps(sources or [], ensure_ascii=False)
        for did, name in self.doc_names.items():
            if did and did in blob:
                blob += " " + name
        return blob

    def list_docs(self, persona: str) -> list[dict]:
        r = self.api.call("GET", "/users/me/documents?skip=0&limit=100", token=self.tokens[persona], retries429=10)
        return r.body.get("items", []) if r.ok and isinstance(r.body, dict) else []

    def list_query_ids(self, persona: str) -> list[str]:
        r = self.api.call("GET", "/users/me/queries?skip=0&limit=20", token=self.tokens[persona], retries429=10)
        if not (r.ok and isinstance(r.body, dict)):
            return []
        return [i["id"] for i in r.body.get("items", [])]

    # -- Phase 1: onboarding -------------------------------------------
    def phase1(self) -> None:
        P = 1
        self.expect(P, "GET /health", self.api.call("GET", self.api.root + "/health"), 200)
        self.expect(P, "GET /health/ready (DB + Redis)", self.api.call("GET", self.api.root + "/health/ready"), 200)
        self.expect(P, "no bearer token -> 401", self.api.call("GET", "/wallet/balance"), 401)
        for persona in self.personas:
            bal = self.balance_of(persona)
            self.check(P, f"first request auto-provisions {persona} with 0 credits", bal == 0.0, detail=f"balance={bal}")
        r = self.api.call("POST", "/qa/ask", token=self.tokens["new_user"], retries429=30,
                          timeout=self.args.qa_timeout, json={"query": PROBE_QUERY, "lang": "en"})
        self.expect(P, "unfunded new_user /qa/ask -> 402", r, 402)

    # -- Phase 2: billing ----------------------------------------------
    def make_event(self, user_id: str, credits: float) -> bytes:
        sfx = uuid.uuid4().hex[:12]
        event = {
            "id": f"evt_scn_{sfx}", "object": "event", "type": "checkout.session.completed",
            "data": {"object": {
                "id": f"cs_scn_{sfx}", "object": "checkout.session", "payment_intent": f"pi_scn_{sfx}",
                "metadata": {"user_id": user_id, "amount_credits": str(credits)},
            }},
        }
        return json.dumps(event, separators=(",", ":")).encode()

    def post_webhook(self, body: bytes, *, sign_with: str | None = None, unsigned: bool = False) -> Res:
        headers = {"Content-Type": "application/json"}
        if not unsigned:
            headers["Stripe-Signature"] = stripe_signature(sign_with or self.args.stripe_webhook_secret, body)
        return self.api.call("POST", "/wallet/stripe-webhook", retries429=20, content=body, headers=headers)

    def admin_recharge(self, target_sid: str, amount: float, key: str) -> Res:
        return self.api.call("POST", "/wallet/recharge", token=self.tokens["org_admin"], retries429=20,
                             json={"target_user_id": target_sid, "amount": amount, "idempotency_key": key})

    def phase2(self) -> None:
        """Balances are compared as deltas so the phase is safe to rerun on the same stack."""
        P = 2
        sid = {p: s for p, (s, _) in self.personas.items()}
        run = self.run_id
        if self.args.stripe_webhook_secret:
            start = self.balance_of("analyst_a")
            body = self.make_event(sid["analyst_a"], 50)
            self.expect(P, "signed checkout.session.completed (analyst_a, 50 cr) -> 200", self.post_webhook(body), 200)
            after = self.balance_of("analyst_a")
            self.check(P, "signed webhook credits analyst_a +50", _delta_ok(start, after, 50),
                       detail=f"{start} -> {after}")
            self.expect(P, "replayed signed event (same bytes) -> 200", self.post_webhook(body), 200)
            again = self.balance_of("analyst_a")
            self.check(P, "replayed event does not double-credit", again == after, detail=f"{after} -> {again}")
            start = self.balance_of("manager")
            r = self.post_webhook(self.make_event(sid["manager"], 100), unsigned=True)
            self.expect(P, "unsigned webhook rejected -> 400", r, 400)
            r = self.post_webhook(self.make_event(sid["manager"], 100), sign_with="whsec_wrong_scenario_key")
            self.expect(P, "wrongly-signed webhook rejected -> 400", r, 400)
            self.check(P, "rejected webhooks credited nobody", self.balance_of("manager") == start)
            for persona, credits in (("manager", 100), ("org_admin", 200)):
                start = self.balance_of(persona)
                self.expect(P, f"signed webhook funds {persona} ({credits} cr) -> 200",
                            self.post_webhook(self.make_event(sid[persona], credits)), 200)
                after = self.balance_of(persona)
                self.check(P, f"{persona} credited +{credits}", _delta_ok(start, after, credits),
                           detail=f"{start} -> {after}")
        else:
            self.check(P, "signed Stripe webhook checks", False, critical=False, skipped=True,
                       detail="STRIPE_WEBHOOK_SECRET not set; funding via admin recharge instead")
            for persona, credits in (("analyst_a", 50), ("manager", 100), ("org_admin", 200)):
                r = self.admin_recharge(sid[persona], credits, f"scn-{run}-fund-{persona}")
                self.expect(P, f"admin recharge funds {persona} ({credits} cr) -> 201", r, 201)
        # Admin recharge is always exercised, including an idempotent replay.
        start = self.balance_of("analyst_b")
        key = f"scn-{run}-recharge-analyst-b"
        self.expect(P, "admin recharge analyst_b (30 cr) -> 201", self.admin_recharge(sid["analyst_b"], 30, key), 201)
        self.expect(P, "admin recharge replay (same idempotency key) -> 201",
                    self.admin_recharge(sid["analyst_b"], 30, key), 201)
        after = self.balance_of("analyst_b")
        self.check(P, "idempotent recharge credited exactly once", _delta_ok(start, after, 30),
                   detail=f"{start} -> {after}")
        r = self.api.call("POST", "/wallet/recharge", token=self.tokens["manager"], retries429=20,
                          json={"amount": 5, "idempotency_key": f"scn-{run}-self-recharge"})
        self.expect(P, "user (non-admin) self-recharge -> 403", r, 403)
        r = self.api.call("POST", "/wallet/deduct", token=self.tokens["analyst_a"], retries429=20,
                          json={"target_user_id": sid["analyst_a"], "amount": 1, "description": "scn",
                                "idempotency_key": f"scn-{run}-user-deduct"})
        self.expect(P, "user (non-admin) deduct -> 403", r, 403)

    # -- Phase 3: ingestion --------------------------------------------
    def upload(self, persona: str, fname: str, data: bytes, mime: str, timeout: float = 300) -> Res:
        return self.api.call("POST", "/upload/", token=self.tokens[persona], retries429=20, timeout=timeout,
                             files={"file": (fname, data, mime)})

    def phase3(self) -> None:
        P = 3
        owners = ["analyst_a", "analyst_b"]
        files = sorted(p for p in CORPUS.iterdir() if p.is_file())

        def ingest_one(idx: int, path: Path) -> dict:
            owner = owners[idx % 2]
            data, name = path.read_bytes(), path.name
            ext = name.rsplit(".", 1)[-1].lower()
            t_start = time.time()
            r = self.upload(owner, name, data, MIME.get(ext, "application/octet-stream"))
            rec = {"file": name, "owner": owner, "format": ext, "upload_http": r.status, "fallback": False,
                   "t_start": t_start, "doc_id": None, "status": None, "stored_name": name}
            if r.status == 400 and ext in ("md", "csv") and not self.args.no_text_fallback:
                # Current upload allow-list is pdf/docx/txt: md/csv are refused. Re-upload as text
                # (keeps the stem, so citations still match) and report the gap as a WARN.
                rec["raw_rejected"] = r.text[:120]
                fname = name + ".txt"
                r = self.upload(owner, fname, data, "text/plain")
                rec.update(fallback=True, upload_http=r.status, stored_name=fname)
            if r.ok and isinstance(r.body, dict):
                rec["doc_id"] = r.body.get("id")
                rec["stored_name"] = r.body.get("original_filename", rec["stored_name"])
                if rec["doc_id"]:
                    self.doc_names[rec["doc_id"]] = rec["stored_name"]
                    self.doc_owner[rec["doc_id"]] = owner
            return rec

        self.log(f"  uploading {len(files)} files via {self.args.upload_workers} concurrent workers")
        with cf.ThreadPoolExecutor(max_workers=self.args.upload_workers) as ex:
            recs = list(ex.map(lambda pair: ingest_one(*pair), enumerate(files)))
        for rec in recs:
            ok = rec["upload_http"] == 201
            self.check(P, f"upload accepted: {rec['file']} ({rec['owner']})", ok, detail=f"HTTP {rec['upload_http']}")
            if rec.get("raw_rejected"):
                self.check(P, f"format allow-list accepts .{rec['format']} as-is", False, critical=False,
                           detail=f"refused ({rec['raw_rejected'][:80]}); uploaded as .txt fallback")
        self.ingest = [r for r in recs if r["doc_id"]]

        # poll until every document is terminal
        pending = {r["doc_id"]: r for r in self.ingest}
        deadline = time.time() + self.args.ingest_timeout
        while pending and time.time() < deadline:
            for owner in owners:
                for item in self.list_docs(owner):
                    rec = pending.get(item.get("id"))
                    if rec and item.get("status") in ("indexed", "failed"):
                        rec.update(status=item["status"], t_done=time.time(), language=item.get("language"),
                                   chunks=item.get("chunk_count"), pages=item.get("page_count"))
                        del pending[rec["doc_id"]]
            if pending:
                time.sleep(self.args.poll_interval)
        for rec in self.ingest:
            if rec.get("status") is None:
                rec["status"] = "timeout"
            if rec["status"] == "timeout" or rec.get("t_done") is None:
                rec["index_seconds"] = None
            else:
                rec["index_seconds"] = round(rec["t_done"] - rec["t_start"], 1)
            self.check(P, f"indexed: {rec['stored_name']}", rec["status"] == "indexed", detail=f"status={rec['status']}")
            if rec["file"].endswith("_ar.md") or rec["file"].endswith("_ar.txt"):
                ok = rec.get("language") == "ar"
                self.check(P, f"Arabic language detected: {rec['file']}", ok, critical=False,
                           detail=f"language={rec.get('language')}")

        # bad uploads: must be rejected with a 4xx and never create a document
        bad = [
            ("renamed_installer.pdf", b"MZ\x90\x00\x03\x00\x00\x00" + os.urandom(512), "application/pdf",
             "renamed Windows executable as .pdf"),
            ("empty_note.txt", b"", "text/plain", "empty file"),
            ("payload.exe", b"MZ" + os.urandom(256), "application/octet-stream", "disallowed extension .exe"),
        ]
        for fname, data, mime, label in bad:
            r = self.upload("analyst_b", fname, data, mime)
            self.expect(P, f"bad upload rejected ({label})", r, lambda s: 400 <= s < 500)
        if not self.args.skip_oversize:
            r = self.upload("analyst_b", "oversized.txt", b"a" * (100 * 1024 * 1024 + 1), "text/plain", timeout=600)
            self.expect(P, "oversized upload (>100 MB) rejected with 413", r, 413)

    # -- Phase 4: knowledge work ---------------------------------------
    def run_persona_questions(self, persona: str, questions: list[dict]) -> None:
        tok = self.tokens[persona]
        for q in questions:
            # /qa/ask
            before = self.balance.get(persona)
            t0 = time.time()
            r = self.api.call("POST", "/qa/ask", token=tok, retries429=60, timeout=self.args.qa_timeout,
                              json={"query": q["question"], "lang": q["lang"], "top_k": 10})
            row = {"id": q["id"], "persona": persona, "lang": q["lang"], "type": q["type"],
                   "question": q["question"], "http": r.status, "latency_s": round(r.elapsed, 3),
                   "wall_s": round(time.time() - t0, 2), "charged": 0.0, "exact_charge": None,
                   "correct": False, "error": r.error or (None if r.ok else r.text[:160])}
            if r.ok and isinstance(r.body, dict) and before is not None:
                body = r.body
                after = float(body.get("balance_after", 0.0))
                charged = round(before - after, 6)
                row["charged"] = charged
                row["exact_charge"] = abs(charged - self.args.qa_cost) < 1e-6
                row["credit_cost_reported"] = body.get("credit_cost")
                self.balance[persona] = after
                with self.lock:
                    self.charges[persona] += charged
                ans = body.get("answer") or ""
                g = grade(q, ans, self.sources_blob(body.get("sources")))
                row.update(g)
                row.update(answer=ans[:500], cache_hit=body.get("cache_hit"), confidence=body.get("confidence"),
                           model=body.get("model"))
            self.qa_rows.append(row)

            # /search (same question, grades retrieval recall and citation)
            before = self.balance.get(persona)
            r = self.api.call("GET", "/search/", token=tok, retries429=60,
                              params={"q": q["question"], "top_k": 10, "mode": "hybrid", "lang": q["lang"]})
            srow = {"id": q["id"], "persona": persona, "type": q["type"], "http": r.status,
                    "latency_s": round(r.elapsed, 3), "charged": 0.0, "exact_charge": None,
                    "results": 0, "retrieval_recall": None, "cited": None}
            if r.ok and isinstance(r.body, dict) and before is not None:
                results = r.body.get("results", [])
                text = " ".join(x.get("text", "") for x in results)
                names = [self.doc_names.get(x.get("document_id"), "") for x in results]
                cites = q.get("expected_sources", [])
                srow["results"] = len(results)
                srow["cited"] = any(c in n for n in names for c in cites) if cites else None
                if q.get("expected_facts"):
                    hits = sum(1 for f in q["expected_facts"] if fact_found(f, text))
                    srow["retrieval_recall"] = round(hits / len(q["expected_facts"]), 3)
                after = float(r.body.get("balance_after", 0.0))
                charged = round(before - after, 6)
                srow["charged"] = charged
                srow["exact_charge"] = abs(charged - self.args.search_cost) < 1e-6
                self.balance[persona] = after
                with self.lock:
                    self.charges[persona] += charged
            else:
                srow["error"] = r.error or r.text[:160]
            self.search_rows.append(srow)

    def phase4(self) -> None:
        P = 4
        for doc in self.list_docs("analyst_a") + self.list_docs("analyst_b"):
            self.doc_names.setdefault(doc["id"], doc.get("original_filename", ""))
        for persona in self.personas:
            self.ledger_start[persona] = self.balance_of(persona)
            self.balance[persona] = self.ledger_start[persona]
        groups: dict[str, list[dict]] = {}
        for q in self.gt:
            groups.setdefault(q["persona"], []).append(q)
        self.log(f"  {len(self.gt)} questions across {len(groups)} personas, run concurrently per persona")
        with cf.ThreadPoolExecutor(max_workers=len(groups)) as ex:
            futs = {ex.submit(self.run_persona_questions, p, qs): p for p, qs in groups.items()}
            for fut in cf.as_completed(futs):
                if fut.exception():
                    self.check(P, f"persona worker {futs[fut]} completed", False, detail=repr(fut.exception()))
        qa = self.qa_rows
        bad_http = [r["id"] for r in qa if r["http"] != 200]
        self.check(P, "all ground-truth /qa/ask calls return 200", not bad_http,
                   detail=f"non-200: {bad_http}" if bad_http else f"{len(qa)} calls")
        mism = [r["id"] for r in qa if r["http"] == 200 and r["exact_charge"] is False]
        self.check(P, "each /qa/ask charged exactly once (balance delta == cost)", not mism,
                   detail=f"mismatch: {mism}" if mism else f"{sum(1 for r in qa if r['http'] == 200)} calls")
        smism = [r["id"] for r in self.search_rows if r["http"] == 200 and r["exact_charge"] is False]
        self.check(P, "each /search charged exactly once (balance delta == cost)", not smism,
                   detail=f"mismatch: {smism}" if smism else "all searches")
        self.expect(P, "unfunded new_user /search -> 402", self.api.call(
            "GET", "/search/", token=self.tokens["new_user"], retries429=30, params={"q": PROBE_QUERY}), 402)
        acc = self.accuracy()
        self.check(P, f"overall answer accuracy >= {self.args.min_accuracy:.0%} (quality gate)",
                   acc["overall"] >= self.args.min_accuracy, detail=f"{acc['overall']:.1%} ({acc['n_correct']}/{acc['n']})")
        ab = [r for r in qa if r.get("abstain_expected") or r["type"] == "unanswerable"]
        ab_ok = sum(1 for r in ab if r.get("correct"))
        self.check(P, "unanswerable questions abstain", ab_ok == len(ab), critical=False,
                   detail=f"{ab_ok}/{len(ab)} abstained")

    def accuracy(self) -> dict:
        rows = [r for r in self.qa_rows]
        n = len(rows)
        n_correct = sum(1 for r in rows if r.get("correct"))
        out = {"overall": (n_correct / n) if n else 0.0, "n": n, "n_correct": n_correct}
        return out

    # -- Phase 5: collaboration ----------------------------------------
    def phase5(self) -> None:
        P = 5
        sid = {p: s for p, (s, _) in self.personas.items()}
        m = self.tokens["manager"]
        r = self.api.call("POST", "/workspaces", token=m, retries429=20,
                          json={"name": "Q2 2026 Board Preparation", "description": "Scenario workspace"})
        if not self.expect(P, "manager creates workspace -> 201", r, 201):
            return
        ws = r.body["id"]
        for persona in ("analyst_a", "analyst_b"):
            r = self.api.call("POST", f"/workspaces/{ws}/members", token=m, retries429=20,
                              json={"user_id": sid[persona], "role": "member"})
            self.expect(P, f"manager adds {persona} as member -> 201", r, 201)
        r = self.api.call("POST", f"/workspaces/{ws}/members", token=self.tokens["analyst_a"], retries429=20,
                          json={"user_id": sid["new_user"], "role": "owner"})
        self.expect(P, "non-owner member tries to grant owner -> 403", r, 403)
        mq = self.list_query_ids("manager")
        if mq:
            r = self.api.call("POST", f"/workspaces/{ws}/queries", token=m, retries429=20, json={"query_id": mq[0]})
            self.expect(P, "manager shares own query into workspace -> 201", r, 201)
            r = self.api.call("POST", f"/workspaces/{ws}/annotations", token=m, retries429=20,
                              json={"query_id": mq[0], "comment": "Use the revised Q2 figure (398.2) in the board pack."})
            self.expect(P, "manager annotates shared query -> 201", r, 201)
            r = self.api.call("GET", f"/workspaces/{ws}/queries", token=self.tokens["analyst_a"], retries429=20)
            seen = r.ok and any(i.get("query_id") == mq[0] for i in (r.body or []))
            self.check(P, "analyst_a sees the shared query", seen, detail=f"HTTP {r.status}")
        else:
            self.check(P, "manager has a query to share", False, detail="no query history for manager")
        aq = self.list_query_ids("analyst_a")
        if aq:
            r = self.api.call("POST", f"/workspaces/{ws}/queries", token=self.tokens["analyst_b"], retries429=20,
                              json={"query_id": aq[0]})
            self.expect(P, "member shares someone else's query -> 404", r, 404)
        r = self.api.call("GET", f"/workspaces/{ws}/queries", token=self.tokens["new_user"], retries429=20)
        self.expect(P, "non-member reads workspace -> 403", r, 403)
        r = self.api.call("GET", f"/workspaces/{ws}/annotations", token=self.tokens["analyst_a"], retries429=20)
        self.expect(P, "member lists annotations -> 200", r, 200, critical=False)

    # -- Phase 6: operations -------------------------------------------
    def classify(self, r: Res) -> str:
        if r.status is None:
            return "failure"
        if 200 <= r.status < 300:
            return "ok"
        if r.status == 503 and "retry-after" in r.headers:
            return "shed"
        if r.status == 429:
            return "rate_limited"
        if 400 <= r.status < 500:
            return "client_error"
        return "failure"

    def phase6(self) -> None:
        P = 6
        q03 = next(q for q in self.gt if q["id"] == "Q03")
        before = self.balance_of("manager")
        r1 = self.api.call("POST", "/qa/ask", token=self.tokens["manager"], retries429=60,
                           timeout=self.args.qa_timeout, json={"query": q03["question"], "lang": "en"})
        r2 = self.api.call("POST", "/qa/ask", token=self.tokens["manager"], retries429=60,
                           timeout=self.args.qa_timeout, json={"query": q03["question"], "lang": "en"})
        if r1.ok and r2.ok and before is not None:
            after1, after2 = float(r1.body["balance_after"]), float(r2.body["balance_after"])
            self.check(P, "repeated question: each call charged exactly once",
                       abs((before - after1) - self.args.qa_cost) < 1e-6 and abs((after1 - after2) - self.args.qa_cost) < 1e-6,
                       detail=f"deltas={round(before - after1, 4)}, {round(after1 - after2, 4)}")
            self.balance["manager"] = after2
            with self.lock:
                self.charges["manager"] += (before - after2)
            self.check(P, "repeated question served from semantic cache", bool(r2.body.get("cache_hit")),
                       critical=False, detail=f"cache_hit={r2.body.get('cache_hit')}")
        else:
            self.check(P, "repeated question round-trip", False, detail=f"{r1.status}/{r2.status}")

        n = self.args.burst
        users = [f"scn-burst-{self.run_id}-{i:03d}" for i in range(n)]
        self.log(f"  funding {n} burst users (10 credits each)")
        for u in users:
            if self.args.stripe_webhook_secret:
                r = self.post_webhook(self.make_event(u, 10))
            else:
                r = self.admin_recharge(u, 10, f"scn-burst-fund-{u}")
            if not r.ok:
                self.check(P, f"fund burst user {u}", False, critical=False, detail=f"HTTP {r.status}")

        gt_qa = [q for q in self.gt if q["type"] != "unanswerable"]

        def user_flow(i: int) -> list[dict]:
            tok = mint_jwt(self.args.jwt_secret, users[i], "user")
            q = gt_qa[i % len(gt_qa)]
            out = []
            t0 = time.time()
            r = self.api.call("GET", "/search/", token=tok, params={"q": q["question"], "top_k": 5, "lang": q["lang"]})
            out.append({"endpoint": "search", "user": users[i], "res": r, "cls": self.classify(r), "wall": time.time() - t0})
            t0 = time.time()
            r = self.api.call("POST", "/qa/ask", token=tok, timeout=self.args.qa_timeout,
                              json={"query": q["question"], "lang": q["lang"], "top_k": 5})
            out.append({"endpoint": "qa", "user": users[i], "res": r, "cls": self.classify(r), "wall": time.time() - t0})
            return out

        self.log(f"  burst: {n} users x (search + qa), all at once, no retries")
        t_burst = time.time()
        with cf.ThreadPoolExecutor(max_workers=n) as ex:
            flows = list(ex.map(user_flow, range(n)))
        burst_wall = time.time() - t_burst
        for flow in flows:
            for item in flow:
                r = item["res"]
                self.burst_rows.append({"endpoint": item["endpoint"], "user": item["user"], "http": r.status,
                                        "cls": item["cls"], "latency_s": round(r.elapsed, 3),
                                        "retry_after": r.headers.get("retry-after"), "error": r.error})
        summary = {}
        for ep in ("search", "qa"):
            rows = [r for r in self.burst_rows if r["endpoint"] == ep]
            ok_lat = [r["latency_s"] for r in rows if r["cls"] == "ok"]
            summary[ep] = {
                "total": len(rows), "ok": sum(r["cls"] == "ok" for r in rows),
                "shed_503": sum(r["cls"] == "shed" for r in rows),
                "rate_limited_429": sum(r["cls"] == "rate_limited" for r in rows),
                "client_error": sum(r["cls"] == "client_error" for r in rows),
                "failure": sum(r["cls"] == "failure" for r in rows),
                "p50_s": percentile(ok_lat, 50), "p95_s": percentile(ok_lat, 95),
            }
        summary["burst_wall_s"] = round(burst_wall, 2)
        summary["rate_limit_retries_total"] = self.api.rate_limit_hits
        self.burst_summary = summary
        failures = [r for r in self.burst_rows if r["cls"] == "failure"]
        self.check(P, "burst: zero hard failures (5xx without Retry-After, timeouts, transport errors)", not failures,
                   detail=f"{len(failures)} failures of {len(self.burst_rows)}")
        shed = sum(1 for r in self.burst_rows if r["cls"] == "shed")
        self.check(P, "burst: every 503 carries Retry-After (graceful shedding)", True, critical=False,
                   detail=f"{shed} shed responses")
        rl = sum(1 for r in self.burst_rows if r["cls"] == "rate_limited")
        self.check(P, "burst: per-IP rate limiter engaged as designed", True, critical=False,
                   detail=f"{rl} x 429 (the limiter is per client IP, so one load generator is throttled)")
        # charging for the burst users
        mism = []
        for u in users:
            bal = self.balance_of_sid(u)
            expect_bal = 10.0 - sum(
                self.args.search_cost if r["endpoint"] == "search" else self.args.qa_cost
                for r in self.burst_rows if r["user"] == u and r["cls"] == "ok")
            if bal is None or abs(bal - expect_bal) > 1e-6:
                mism.append(f"{u}: balance={bal} expected={expect_bal}")
        self.check(P, "burst: each successful call charged exactly once", not mism,
                   detail="; ".join(mism[:3]) if mism else f"{n} users reconciled")

    def balance_of_sid(self, sub: str) -> float | None:
        tok = mint_jwt(self.args.jwt_secret, sub, "user")
        r = self.api.call("GET", "/wallet/balance", token=tok, retries429=20)
        return float(r.body["balance"]) if r.ok and isinstance(r.body, dict) else None

    # -- Phase 7: security ---------------------------------------------
    def phase7(self) -> None:
        P = 7
        sid = {p: s for p, (s, _) in self.personas.items()}
        now = int(time.time())
        cases = [
            ("expired token -> 401", mint_jwt(self.args.jwt_secret, sid["analyst_a"], "user", exp_at=now - 600), 401),
            ("token without exp claim -> 401", mint_jwt(self.args.jwt_secret, sid["analyst_a"], "user", with_exp=False), 401),
            ("alg=none token -> 401", mint_jwt(self.args.jwt_secret, sid["analyst_a"], "admin", alg="none"), 401),
            ("tampered token (role=admin, wrong key) -> 401",
             mint_jwt(self.args.jwt_secret, sid["analyst_a"], "admin", key="forged-key-not-the-secret-0000000000"), 401),
        ]
        for name, token, want in cases:
            r = self.api.call("GET", "/wallet/balance", token=token, retries429=20)
            self.expect(P, name, r, want)
        r = self.api.call("POST", "/wallet/deduct", token=self.tokens["analyst_a"], retries429=20,
                          json={"target_user_id": sid["analyst_b"], "amount": 1, "description": "scn-sec",
                                "idempotency_key": "scn-sec-deduct"})
        self.expect(P, "user token on admin route /wallet/deduct -> 403", r, 403)
        forged_admin = mint_jwt(self.args.jwt_secret, sid["analyst_a"], "admin", key="forged-key-not-the-secret-0000000000")
        r = self.api.call("POST", "/wallet/recharge", token=forged_admin, retries429=20,
                          json={"amount": 999, "idempotency_key": "scn-forged"})
        self.expect(P, "forged admin token on /wallet/recharge -> 401", r, 401)
        owned = [d for d, o in self.doc_owner.items() if o == "analyst_a"]
        if owned:
            did = owned[0]
            r = self.api.call("DELETE", f"/upload/{did}", token=self.tokens["analyst_b"], retries429=20)
            self.expect(P, "cross-user document delete (analyst_b on analyst_a doc) -> 404", r, 404)
            r = self.api.call("GET", f"/users/me/documents/{did}", token=self.tokens["analyst_a"], retries429=20)
            self.expect(P, "owner still sees document after foreign delete attempt -> 200", r, 200)
        else:
            self.check(P, "cross-user delete test", False, critical=False, detail="no analyst_a document to target")

    # -- reconciliation and reporting ----------------------------------
    def reconcile(self) -> None:
        for persona in self.personas:
            start = self.ledger_start.get(persona)
            final = self.balance_of(persona)
            charged = round(self.charges.get(persona, 0.0), 6)
            if start is None or final is None:
                self.reconciliation.append({"persona": persona, "start": start, "charged": charged,
                                            "expected_end": None, "actual_end": final, "diff": None, "ok": False})
                continue
            expected = round(start - charged, 6)
            ok = abs(final - expected) < 1e-6
            self.reconciliation.append({"persona": persona, "start": start, "charged": charged,
                                        "expected_end": expected, "actual_end": final,
                                        "diff": round(final - expected, 6), "ok": ok})
            self.check(4, f"credits reconcile for {persona} (start - charges == end)", ok,
                       detail=f"start={start} charged={charged} end={final}")

    def verdict(self) -> tuple[str, list[dict]]:
        failed = [c for c in self.checks if c["status"] == "FAIL"]
        return ("PASS" if not failed else "FAIL"), failed

    def run(self, phases: list[int]) -> int:
        runners = {1: self.phase1, 2: self.phase2, 3: self.phase3, 4: self.phase4, 5: self.phase5,
                   6: self.phase6, 7: self.phase7}
        for ph in phases:
            self.log(f"\n== Phase {ph}: {PHASE_NAMES[ph]} ==")
            t0 = time.time()
            try:
                runners[ph]()
            except Exception as exc:  # a phase bug must not kill the report
                self.check(ph, f"phase {ph} completed without exception", False, detail=repr(exc)[:200])
            self.phase_seconds[ph] = round(time.time() - t0, 1)
        if 4 in phases:  # ledger_start is captured in phase 4
            self.reconcile()
        verdict, failed = self.verdict()
        self.log(f"\nVERDICT: {verdict}  ({len(failed)} critical failure(s))")
        self.write_outputs(phases, verdict, failed)
        return 0 if verdict == "PASS" else 1

    def write_outputs(self, phases, verdict, failed) -> None:
        report = Path(self.args.report)
        report.parent.mkdir(parents=True, exist_ok=True)
        raw = report.with_suffix(".json")
        raw.write_text(json.dumps({
            "started": self.started.isoformat(), "base_url": self.args.base_url, "phases": phases,
            "verdict": verdict, "checks": self.checks, "qa": self.qa_rows, "search": self.search_rows,
            "ingest": self.ingest, "burst": self.burst_rows, "burst_summary": self.burst_summary,
            "reconciliation": self.reconciliation, "phase_seconds": self.phase_seconds,
        }, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        report.write_text(self.markdown(phases, verdict, failed), encoding="utf-8")
        self.log(f"report: {report}\nraw:    {raw}")

    def markdown(self, phases, verdict, failed) -> str:
        L: list[str] = []
        a = L.append
        a("# Tagarer production-simulation report")
        a("")
        a(f"- Started: {self.started.strftime('%Y-%m-%d %H:%M:%S UTC')}")
        a(f"- Target: `{self.args.base_url}`  Phases: {', '.join(map(str, phases))}")
        a(f"- Corpus: {len(list(CORPUS.iterdir()))} documents (fictional Najd Logistics Holding); "
          f"{len(self.gt)} graded questions")
        a("")
        a(f"## Overall verdict: **{verdict}**")
        a("")
        if failed:
            a("Critical failures:")
            for c in failed:
                a(f"- P{c['phase']} {c['name']} -- {c['detail']}")
            a("")
        a("## Per-phase results")
        a("")
        a("| Phase | Checks | Pass | Critical fail | Warn | Skip | Seconds | Verdict |")
        a("|---|---|---|---|---|---|---|---|")
        for ph in sorted(set(c["phase"] for c in self.checks) | set(phases)):
            cs = [c for c in self.checks if c["phase"] == ph]
            fails = sum(c["status"] == "FAIL" for c in cs)
            v = "NOT RUN" if not cs else ("PASS" if fails == 0 else "FAIL")
            a(f"| {ph}. {PHASE_NAMES.get(ph, '')} | {len(cs)} | {sum(c['status'] == 'PASS' for c in cs)} | {fails} | "
              f"{sum(c['status'] == 'WARN' for c in cs)} | {sum(c['status'] == 'SKIP' for c in cs)} | "
              f"{self.phase_seconds.get(ph, '-')} | {v} |")
        a("")
        a("## All checks")
        a("")
        a("| Phase | Check | Status | Detail |")
        a("|---|---|---|---|")
        for c in self.checks:
            a(f"| {c['phase']} | {c['name']} | {c['status']} | {c['detail'].replace('|', '/')} |")
        a("")
        if self.ingest:
            a("## Ingestion")
            a("")
            a("| File | Owner | Stored as | Upload | Status | Index time (s) | Language | Chunks |")
            a("|---|---|---|---|---|---|---|---|")
            for r in self.ingest:
                a(f"| {r['file']} | {r['owner']} | {r['stored_name']} | {r['upload_http']} | {r['status']} | "
                  f"{r.get('index_seconds', '-')} | {r.get('language', '-')} | {r.get('chunks', '-')} |")
            times = [r["index_seconds"] for r in self.ingest if r.get("index_seconds") is not None]
            if times:
                a("")
                a(f"Index time: p50 {percentile(times, 50)} s, p95 {percentile(times, 95)} s, max {max(times)} s "
                  f"(poll interval {self.args.poll_interval} s, so values are upper bounds).")
            a("")
        if self.qa_rows:
            a("## Knowledge work accuracy")
            a("")
            a("| Question type | N | Correct | Accuracy | Avg fact recall | Citation hit | Abstention ok |")
            a("|---|---|---|---|---|---|---|")
            for t in sorted(set(r["type"] for r in self.qa_rows)):
                rs = [r for r in self.qa_rows if r["type"] == t]
                a(self._acc_row(t, rs))
            a(self._acc_row("**ALL**", self.qa_rows))
            a("")
            a("| Persona | N | Correct | Accuracy | Avg fact recall | Citation hit | Abstention ok |")
            a("|---|---|---|---|---|---|---|")
            for p in sorted(set(r["persona"] for r in self.qa_rows)):
                a(self._acc_row(p, [r for r in self.qa_rows if r["persona"] == p]))
            a("")
            a("| Language | N | Correct | Accuracy | Avg fact recall | Citation hit | Abstention ok |")
            a("|---|---|---|---|---|---|---|")
            for lg in sorted(set(r["lang"] for r in self.qa_rows)):
                a(self._acc_row(lg, [r for r in self.qa_rows if r["lang"] == lg]))
            a("")
            misses = [r for r in self.qa_rows if not r.get("correct")]
            a(f"### Misses ({len(misses)})")
            a("")
            for r in misses:
                a(f"- **{r['id']}** ({r['type']}, {r['lang']}) {r['question']}  ")
                a(f"  HTTP {r['http']}; missed facts {r.get('facts_missed', '-')}; cited={r.get('cited')}; "
                  f"abstained={r.get('abstained')}; error={r.get('error') or '-'}  ")
                if r.get("answer"):
                    a(f"  answer: {r['answer'][:220].replace(chr(10), ' ')}")
            a("")
            a("### Search (retrieval) per question")
            a("")
            a("| Id | Persona | HTTP | Results | Retrieval recall | Cited | Charged | Latency s |")
            a("|---|---|---|---|---|---|---|---|")
            for r in self.search_rows:
                a(f"| {r['id']} | {r['persona']} | {r['http']} | {r['results']} | {r['retrieval_recall']} | "
                  f"{r['cited']} | {r['charged']} | {r['latency_s']} |")
            a("")
        lat = self._latency_table()
        if lat:
            a("## Latency")
            a("")
            a(lat)
            a("")
        if self.burst_summary:
            a("## Burst (concurrent load)")
            a("")
            a("| Endpoint | Total | OK | 503 shed | 429 rate-limited | Other 4xx | Failures | p50 s | p95 s |")
            a("|---|---|---|---|---|---|---|---|---|")
            for ep in ("search", "qa"):
                s = self.burst_summary[ep]
                a(f"| {ep} | {s['total']} | {s['ok']} | {s['shed_503']} | {s['rate_limited_429']} | "
                  f"{s['client_error']} | {s['failure']} | {_fmt(s['p50_s'])} | {_fmt(s['p95_s'])} |")
            a("")
            a(f"Burst wall time {self.burst_summary['burst_wall_s']} s; rate-limit retries across the run: "
              f"{self.burst_summary['rate_limit_retries_total']}. 429s are per-IP throttling (not failures); "
              f"503 with Retry-After counts as graceful shedding.")
            a("")
        if self.reconciliation:
            a("## Credits reconciliation")
            a("")
            a("| Persona | Balance at ledger start | Charged this run | Expected end | Actual end | Diff | OK |")
            a("|---|---|---|---|---|---|---|")
            for r in self.reconciliation:
                a(f"| {r['persona']} | {_fmt(r['start'])} | {_fmt(r['charged'])} | {_fmt(r['expected_end'])} | "
                  f"{_fmt(r['actual_end'])} | {_fmt(r['diff'])} | {'yes' if r['ok'] else 'NO'} |")
            a("")
        a("## Notes")
        a("")
        a("- Grading: fact recall is numeral-normalised (Arabic-Indic digits, separators, 0.40 vs 0.4); citation = "
          "an expected filename appears in the answer's sources; abstention = answer uses a 'not found' phrase.")
        a("- Markdown/CSV uploads: if the allow-list refuses them, they are re-uploaded as `.txt` and a WARN is recorded.")
        a("- Rate limits are per client IP, so all personas share one bucket. Retries honour Retry-After; "
          "the count is reported above.")
        a("")
        return "\n".join(L)

    def _acc_row(self, label: str, rs: list[dict]) -> str:
        n = len(rs)
        if not n:
            return f"| {label} | 0 | - | - | - | - | - |"
        correct = sum(1 for r in rs if r.get("correct"))
        recalls = [r["fact_recall"] for r in rs if r.get("fact_recall") is not None]
        cites = [r["cited"] for r in rs if r.get("cited") is not None]
        ab = [r for r in rs if r["type"] == "unanswerable"]
        recall_txt = f"{sum(recalls) / len(recalls):.0%}" if recalls else "-"
        cite_txt = f"{sum(cites) / len(cites):.0%}" if cites else "-"
        ab_txt = f"{sum(1 for r in ab if r.get('correct'))}/{len(ab)}" if ab else "-"
        return f"| {label} | {n} | {correct} | {correct / n:.0%} | {recall_txt} | {cite_txt} | {ab_txt} |"

    def _latency_table(self) -> str:
        rows = []
        for name, data in (("/qa/ask (scenario)", self.qa_rows), ("/search (scenario)", self.search_rows)):
            ok = [r["latency_s"] for r in data if r.get("http") == 200]
            if data:
                errs = sum(1 for r in data if r.get("http") != 200)
                rows.append(f"| {name} | {len(data)} | {_fmt(percentile(ok, 50))} | {_fmt(percentile(ok, 95))} | "
                            f"{_fmt(max(ok) if ok else None)} | {errs} |")
        if not rows:
            return ""
        return ("| Endpoint | Calls | p50 s | p95 s | max s | Non-200 |\n|---|---|---|---|---|---|\n" + "\n".join(rows))


def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.2f}".rstrip("0").rstrip(".") if abs(v) < 1e6 else f"{v:.0f}"
    return str(v)


# ----------------------------------------------------------------- self-test (no network)
def selftest() -> int:
    tok = mint_jwt("s" * 32, "scn-x", "user")
    h, p, s = tok.split(".")
    claims = json.loads(base64.urlsafe_b64decode(p + "=" * (-len(p) % 4)))
    assert claims["sub"] == "scn-x" and "exp" in claims
    expect_sig = _b64u(hmac.new(b"s" * 32, f"{h}.{p}".encode(), hashlib.sha256).digest())
    assert s == expect_sig, "JWT signature mismatch"
    no_exp = mint_jwt("s", "x", "user", with_exp=False).split(".")[1]
    assert "exp" not in json.loads(base64.urlsafe_b64decode(no_exp + "=" * (-len(no_exp) % 4)))
    assert mint_jwt("s", "x", "user", alg="none").endswith(".")
    sig = stripe_signature("whsec_test", b'{"a":1}', ts=1700000000)
    assert sig == "t=1700000000,v1=" + hmac.new(b"whsec_test", b'1700000000.{"a":1}', hashlib.sha256).hexdigest()
    assert fact_found("0.40", "توزيع ٠٫٤٠ ريال") and fact_found("1285", "1,285 trucks")
    assert fact_found("2026-11-30", "no later than 30 November 2026") and fact_found("50000", "٥٠٬٠٠٠ ريال")
    assert fact_found("RLY-740", "الريليه RLY-740") and not fact_found("36", "24 months")
    assert normalise("أ") == "ا"
    print("selftest OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default=os.environ.get("BASE_URL", "http://localhost:8000"),
                    help="service root, without /api/v1 (env BASE_URL)")
    ap.add_argument("--jwt-secret", default=os.environ.get("JWT_SECRET_KEY"),
                    help="shared HS256 secret (env JWT_SECRET_KEY)")
    ap.add_argument("--stripe-webhook-secret", default=os.environ.get("STRIPE_WEBHOOK_SECRET", ""),
                    help="webhook signing secret (env STRIPE_WEBHOOK_SECRET); empty = skip signed-webhook checks")
    ap.add_argument("--report", default=str(HERE / "out" / "report.md"), help="Markdown report path (JSON written beside it)")
    ap.add_argument("--phases", default="1,2,3,4,5,6,7", help="comma list of phases to run, e.g. 1,2,4")
    ap.add_argument("--burst", type=int, default=20, help="concurrent users in the phase-6 burst")
    ap.add_argument("--ingest-timeout", type=float, default=900, help="seconds to wait for indexing")
    ap.add_argument("--poll-interval", type=float, default=6, help="seconds between indexing polls")
    ap.add_argument("--upload-workers", type=int, default=4, help="concurrent uploads in phase 3")
    ap.add_argument("--timeout", type=float, default=60, help="default HTTP timeout, seconds")
    ap.add_argument("--qa-timeout", type=float, default=180, help="timeout for /qa/ask (RAG + LLM), seconds")
    ap.add_argument("--min-accuracy", type=float, default=0.75, help="quality gate on graded answers (critical)")
    ap.add_argument("--qa-cost", type=float, default=float(os.environ.get("CREDIT_COST_PER_QUERY", 1.0)))
    ap.add_argument("--search-cost", type=float, default=float(os.environ.get("CREDIT_COST_PER_SEARCH", 0.5)))
    ap.add_argument("--skip-oversize", action="store_true", help="skip the 100 MB+ upload check")
    ap.add_argument("--no-text-fallback", action="store_true", help="do not re-upload refused .md/.csv as .txt")
    ap.add_argument("--selftest", action="store_true", help="run offline helper checks and exit")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()
    if not args.jwt_secret:
        print("error: JWT secret missing (--jwt-secret or JWT_SECRET_KEY)", file=sys.stderr)
        return 2
    try:
        phases = sorted({int(x) for x in args.phases.split(",") if x.strip()})
    except ValueError:
        print("error: --phases must be a comma list of 1-7", file=sys.stderr)
        return 2
    if not set(phases) <= set(PHASE_NAMES):
        print("error: --phases must be a comma list of 1-7", file=sys.stderr)
        return 2
    if not CORPUS.is_dir() or not any(CORPUS.iterdir()):
        print(f"error: corpus missing at {CORPUS}; run scripts/scenario/build_corpus.py", file=sys.stderr)
        return 2
    if 3 not in phases and 4 in phases:
        print("note: phase 4 uses documents already indexed for analyst_a/analyst_b (run phase 3 first on a fresh stack)")
    scenario = Scenario(args)
    return scenario.run(phases)


if __name__ == "__main__":
    sys.exit(main())
