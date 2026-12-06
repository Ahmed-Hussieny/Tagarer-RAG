# Tagarer AI Service

A backend AI feature service for the main Tagarer app: bilingual (Arabic and
English) document intelligence with cited question answering, hybrid search,
chat with memory, trends and anomaly detection, workspaces, and credit metering.

The main Tagarer app owns identity, issues the JWTs, and provides the user
interface. This service verifies those JWTs (shared secret, HS256) and meters
credits per operation. It has no login, registration or refresh endpoints of its own.

**One deployment serves one tenant's corpus.** See *Deployment scope* below.

## Package contents

| Path | What |
|---|---|
| `backend/` | FastAPI service: `app/api` (routers), `app/core` (RAG, retrieval, embeddings, cache, credits, tasks), `app/models`, `app/schemas`, `alembic/` migrations, `tests/` |
| `scripts/` | `seed_demo.py` and `demo-docs/` (demo user and sample documents), `seed_corpus.py` (synthetic corpus), `verify_demo.py` (end-to-end checks), `scenario/` (production simulation: bilingual corpus, personas, ground-truth checks) |
| `docker-compose.dev.yml` | local development stack: PostgreSQL (pgvector), Redis, Ollama, backend |
| `docker-compose.prod.yml` | production stack: PostgreSQL, Redis, backend |
| `.env.example` | production configuration template; copy it to `.env` |
| `locustfile.py`, `loadtest_config.json` | load-test scenarios and latency budgets |
| `prometheus.yml` | example scrape configuration for `/metrics` |
| `Makefile` | shortcuts for the commands below |
| (documentation) | in `../docs/`: four PDFs and their LaTeX sources; start with `../READ-ME-FIRST.pdf` |

## Requirements

- Docker with Compose (the stack runs in containers).
- Python 3.11, only to run the tests on the host.

## Quick start (local development)

```bash
cp .env.example .env
```

Edit `.env` for local development: `AI_PROVIDER=ollama`, `EMBEDDING_MODEL=nomic-embed-text`,
`EMBEDDING_DIMENSIONS=768`. Then:

```bash
docker compose -f docker-compose.dev.yml up -d --build
docker exec tagarer-ollama ollama pull nomic-embed-text
docker exec tagarer-ollama ollama pull qwen2.5:1.5b-instruct

# migrations run inside the backend container
docker compose -f docker-compose.dev.yml exec backend alembic upgrade head

# optional: demo documents, with their indexing status
docker compose -f docker-compose.dev.yml exec backend python scripts/seed_demo.py
```

- API: http://localhost:8000/api/v1
- Interactive API docs: http://localhost:8000/docs (development only)
- Liveness: `GET /health`. Readiness (database and Redis): `GET /health/ready`.
- `make dev`, `make migrate` and `make seed` run the same steps from the repository root.

Run the end-to-end checks against the running stack:

```bash
docker compose -f docker-compose.dev.yml exec backend python scripts/verify_demo.py
```

## Authentication contract

- Header `Authorization: Bearer <JWT>` on every `/api/v1` endpoint except the Stripe webhook.
- HS256 with the shared `JWT_SECRET_KEY`. Required claims: `sub` (the user id) and `exp`.
  Optional: `email`, `full_name`, `workspace_id`, `role` (default `user`; `admin` unlocks
  `POST /wallet/recharge` and `POST /wallet/deduct`).
- A `sub` seen for the first time is provisioned with 0 credits.
- Missing, invalid or expired token: `401`. Valid token without the required role: `403`.

## Deployment scope

Retrieval runs over the whole indexed corpus of the deployment. Every authenticated
user can search and receive citations from any document in it. One instance therefore
serves one tenant. Do not point two tenants at the same instance.

## Configuration

All settings come from the environment (see `.env.example`).

| Variable | Notes |
|---|---|
| `ENVIRONMENT` | `production` by default. `development` enables the API docs and allows placeholder secrets. |
| `JWT_SECRET_KEY` | shared with the main app; at least 32 characters outside development |
| `AI_PROVIDER` | `ollama` for local development; `openai` for production (any OpenAI-compatible endpoint) |
| `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS` | must match the database column (768 for `nomic-embed-text`, 1536 for `text-embedding-3-small`). Changing the width requires re-indexing. |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_LLM_MODEL`, `OPENAI_EMBEDDING_MODEL` | required when `AI_PROVIDER=openai` |
| `LLM_MAX_CONCURRENCY`, `LLM_QUEUE_TIMEOUT_SECONDS` | bound on concurrent LLM generations; callers that wait too long get `503` with `Retry-After` |
| `SEMANTIC_CACHE_THRESHOLD` | similarity needed to replay a cached answer (default 0.97) |
| `POSTGRES_*`, `REDIS_HOST`, `REDIS_PORT` | data stores |
| `STRIPE_SECRET_KEY`, `STRIPE_WEBHOOK_SECRET` | top-ups; outside development the webhook fails closed (`503`) without the secret |
| `RATE_LIMIT_ENABLED` | keep `true` in production |
| `SENTRY_DSN`, `LOG_LEVEL`, `LOG_FORMAT`, `CORS_ORIGINS` | operations |

## Production

```bash
docker compose -f docker-compose.prod.yml up -d
docker compose -f docker-compose.prod.yml exec backend alembic upgrade head
```

- Requires `AI_PROVIDER=openai`, a strong `JWT_SECRET_KEY`, and `RATE_LIMIT_ENABLED=true`.
  The service refuses to start with a weak secret or the default database password.
- Back up the database before migrations 003 and 004, which change data.
- The backend port is bound to `127.0.0.1`. Routing, TLS and ingress belong to the main
  app's gateway.
- Full steps, rollback and troubleshooting: the Operations chapter of `docs/TECHNICAL-REFERENCE.pdf`.

## Tests and checks

```bash
make venv     # once: .venv with backend and dev dependencies
make test     # test suite (needs PostgreSQL with pgvector and Redis reachable)
make lint     # ruff functional gate
```

The test suite runs with `ENVIRONMENT=test`. CI runs it against PostgreSQL and Redis
service containers.

## Production simulation

`scripts/scenario/README.md` describes the scenario runner: it seeds a bilingual
corpus, drives personas through every feature and checks answers against a
ground-truth file.

## Documentation

The `docs/` folder next to this one holds the Quick Start, Integration Handbook, Acceptance Guide and Technical
Reference (architecture, database schema, API reference, security, performance, operations, ADR decision records).
