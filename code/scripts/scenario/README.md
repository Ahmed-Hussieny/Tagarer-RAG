# Production-simulation scenario

An end-to-end run that plays the main Tagarer app against the document-intelligence
service: onboarding, billing, concurrent ingestion, graded knowledge work,
team collaboration, a load burst and security spot-checks. It produces a Markdown
report with a PASS/FAIL verdict.

The corpus is fictional. **Najd Logistics Holding** is a Saudi road-freight group
with three subsidiaries (Freight, Cold Chain, Warehousing). Its competitors are
Hijaz Express and Gulf Bridge Carriers. The regulator is the (fictional) National
Freight Regulatory Authority, and the market research firm is (fictional) Ridge
Analytics Partners. Figures are internally consistent on purpose.

## Contents

| Path | What it is |
|---|---|
| `corpus/` | 16 documents: 4 Arabic, 6 md, 3 txt, 4 csv, 2 pdf, 1 docx |
| `build_corpus.py` | Generates `corpus/` (stdlib, plus reportlab and python-docx). Run once. |
| `ground_truth.json` | 40 graded questions with expected facts, sources and type |
| `grading.py` | Numeral-normalised fact matching, citation and abstention checks |
| `check_ground_truth.py` | Offline check: every fact is in its named source, or a declared derivation |
| `run_scenario.py` | The runner. Writes `out/report.md` and `out/report.json` |

Question mix (40): single-fact 11, arabic 7, multi-doc 6, unanswerable 6,
table-lookup 5, temporal/superseded 3, conflict-detection 2. Personas: org admin 8,
analyst A 11, analyst B 12, manager 9. Of the 40, 33 are English and 7 are Arabic.

Traps built into the corpus:

- **Superseded figure.** Q2 2026 revenue was 412.6 in the preliminary report and the board minutes. The revised report says 398.2.
- **Conflicting numbers.** Management says a 16.1% market share, and Ridge says 14.2%. The internal fleet count is 1,285 trucks, and Ridge estimates 1,240.
- **Combined facts.** H1 revenue needs two quarters. The SLA breach needs the KPI file and the SLA.
- **Arabic-only facts.** The dividend, the reefer purchase, the regulator's 36-month retention rule and the RLY-740 relay each appear only in Arabic documents.
- **Unanswerable.** Q3 revenue, the CEO's address, the Riyadh rent and the Dammam rent are not in the corpus. The correct behaviour is to abstain.

## Running it

Prerequisites: Docker, and a `.env` with a real `JWT_SECRET_KEY` (32+ characters)
and `STRIPE_WEBHOOK_SECRET` (`whsec_...`), matching what the stack is started with.
Python 3.11+ with `httpx` on the host.

```bash
# 1. Bring up the dev stack and apply migrations (Makefile: make dev && make migrate)
docker compose -f docker-compose.dev.yml up -d --build
docker compose -f docker-compose.dev.yml exec backend alembic upgrade head

# 2. Offline checks (no stack needed)
python scripts/scenario/check_ground_truth.py
python scripts/scenario/run_scenario.py --selftest

# 3. The scenario
python scripts/scenario/run_scenario.py \
  --base-url http://localhost:8000 \
  --jwt-secret "$JWT_SECRET_KEY" \
  --stripe-webhook-secret "$STRIPE_WEBHOOK_SECRET" \
  --report scripts/scenario/out/report.md

# Useful variants
python scripts/scenario/run_scenario.py --phases 1,2,4 ...     # select phases
python scripts/scenario/run_scenario.py --burst 40 ...         # bigger burst
python scripts/scenario/run_scenario.py --ingest-timeout 1200 --skip-oversize ...
```

Environment variables work in place of flags: `BASE_URL`, `JWT_SECRET_KEY`,
`STRIPE_WEBHOOK_SECRET`, `CREDIT_COST_PER_QUERY` (default 1.0) and
`CREDIT_COST_PER_SEARCH` (default 0.5).

Exit code: `0` if every critical check passed, `1` if any critical check failed,
`2` for a configuration error. Non-critical misses show as WARN and do not fail the run.

Notes for the operator:

- Phase 4 expects the corpus to be indexed. Run phases 1–3 first on a fresh stack, or the answers will be empty.
- The rate limits are per client IP, so every persona shares one bucket. The runner honours `Retry-After` on the sequential phases (so the run is slower, not failing). The burst (phase 6) sends its requests without retries, so its 429s are reported as throttling, not as failures. To measure raw capacity, start the backend with `RATE_LIMIT_ENABLED=false` and re-run phase 6.
- Phase 2 without a webhook secret falls back to admin recharge, and the webhook checks are marked SKIP.
- Counts are compared as deltas, and idempotency keys include a per-run id, so the scenario can be re-run on the same stack.

## What each phase proves

| Phase | Proves |
|---|---|
| 1 Onboarding | `/health` and `/health/ready` (DB and Redis) are up. Unknown users are auto-provisioned at 0 credits. A request without a token gets 401. An unfunded `/qa/ask` gets 402. |
| 2 Billing | A correctly signed `checkout.session.completed` credits exactly once, and a replay adds nothing. Unsigned and wrongly signed webhooks get 400 and credit no one. Admin recharge works and is idempotent. Non-admin recharge and deduct get 403. |
| 3 Ingestion | Two analysts upload the corpus concurrently. Every document reaches `indexed`, and the index time per document is measured. Bad uploads (a renamed executable, an empty file, `.exe`, over 100 MB) get 4xx and never create a document. |
| 4 Knowledge | Each persona asks its questions concurrently, both `/qa/ask` and `/search`. Each answer is graded on fact recall, citation, and abstention. Each call is charged exactly once (the balance delta equals the cost), and the ledger reconciles. Accuracy has a quality gate, `--min-accuracy` (default 0.75). |
| 5 Collaboration | The manager creates a workspace and adds members. A non-owner cannot grant owner (403). A member cannot share someone else's query (404). A non-member cannot read (403). |
| 6 Operations | Repeated questions are charged each time, and a repeat is served from cache. A concurrent burst of N users doing search plus QA has zero hard failures. Shed 503s and 429s are counted separately. Burst users reconcile. |
| 7 Security | Expired, no-`exp` and `alg=none` tokens get 401, and so does a tampered admin token. A user token on an admin route gets 403. Deleting another user's document gets 404, and the owner still has it. |

Critical checks fail the run. The quality gate and the spec-driven security
expectations (phase 5 sharing 404, phase 3 bad uploads) are critical too, so a
failure there is a real finding, not a flaky test.

## Output

- `out/report.md`: verdict, per-phase tables, every check, ingestion table, accuracy by type/persona/language, misses with answers, search per question, latency, burst table, credits reconciliation.
- `out/report.json`: the same data raw, for diffing between runs.
