import asyncio
import logging
import time

import sentry_sdk
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_fastapi_instrumentator import Instrumentator
from redis import asyncio as aioredis
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from sqlalchemy import text
from starlette.routing import Match

from app.api import router
from app.core.config import settings
from app.core.database import async_session
from app.core.logging_config import setup_logging
from app.core.metrics import ERROR_COUNTER, REQUEST_DURATION
from app.core.rate_limiter import limiter

setup_logging()
logger = logging.getLogger(__name__)

IS_DEVELOPMENT = settings.ENVIRONMENT == "development"
DOCS_PATHS = ("/docs", "/redoc", "/docs/oauth2-redirect")

# Initialise Sentry if DSN is configured
if settings.SENTRY_DSN:
    sentry_sdk.init(
        dsn=settings.SENTRY_DSN,
        environment=settings.ENVIRONMENT,
        traces_sample_rate=0.1,
    )


app = FastAPI(
    title="Tagarer AI Service",
    description="AI feature service (RAG document intelligence) for the main Tagarer app",
    version="0.2.0",
    docs_url="/docs" if IS_DEVELOPMENT else None,
    redoc_url="/redoc" if IS_DEVELOPMENT else None,
    openapi_url="/openapi.json" if IS_DEVELOPMENT else None,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)  # type: ignore[arg-type]  # slowapi handler typing

origins = [o.strip() for o in settings.CORS_ORIGINS.split(",") if o.strip()]
allow_creds = False if "*" in origins else True
if "*" in origins and not IS_DEVELOPMENT:
    logger.warning("CORS_ORIGINS contains '*' outside development; restrict it to the front-end origin(s)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=allow_creds,
    allow_methods=["*"],
    allow_headers=["*"],
)

Instrumentator().instrument(app).expose(app)

app.include_router(router, prefix="/api/v1")


def _route_template(request: Request) -> str:
    """Route template (e.g. /api/v1/documents/{doc_id}) so metric labels stay low-cardinality."""
    for route in app.routes:
        match, _ = route.matches(request.scope)
        if match == Match.FULL:
            return getattr(route, "path", "unmatched")
    return "unmatched"


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    if not IS_DEVELOPMENT:
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    # Swagger UI in development needs its own scripts/styles, so CSP is skipped only there.
    if not (IS_DEVELOPMENT and request.url.path.startswith(DOCS_PATHS)):
        response.headers["Content-Security-Policy"] = "default-src 'none'; frame-ancestors 'none'"
    return response


@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    start = time.time()
    try:
        response = await call_next(request)
        status = "success" if response.status_code < 400 else "error"
        REQUEST_DURATION.labels(
            endpoint=_route_template(request),
            method=request.method,
            status=status,
        ).observe(time.time() - start)
        return response
    except Exception as e:
        ERROR_COUNTER.labels(
            endpoint=_route_template(request),
            error_type=type(e).__name__,
        ).inc()
        raise


@app.get("/health")
async def health():
    """Liveness: the process is up. Does not touch dependencies."""
    return {"status": "ok", "environment": settings.ENVIRONMENT}


async def _check_db() -> None:
    async with async_session() as session:
        await session.execute(text("SELECT 1"))


async def _check_redis() -> None:
    client = aioredis.Redis.from_url(settings.REDIS_URL, socket_connect_timeout=1, socket_timeout=1)
    try:
        await client.ping()
    finally:
        await client.aclose()


@app.get("/health/ready")
async def health_ready():
    """Readiness: DB and Redis reachable, each with a short timeout. Never raises."""
    failed = []
    for name, check in (("database", _check_db), ("redis", _check_redis)):
        try:
            await asyncio.wait_for(check(), timeout=2)
        except Exception as exc:
            logger.warning("Readiness check failed for %s: %s", name, type(exc).__name__)
            failed.append(name)
    if failed:
        return JSONResponse(status_code=503, content={"status": "unavailable", "failed": failed})
    return {"status": "ready"}
