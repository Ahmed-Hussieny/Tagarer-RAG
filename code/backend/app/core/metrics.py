"""Custom Prometheus metrics for Tagarer AI Platform.

Defines all application-level metrics: LLM token usage, vector search latency,
error rates, request throughput, credit usage, and document indexing.
"""

from prometheus_client import Counter, Histogram

# ---------------------------------------------------------------------------
# LLM / Token metrics
# ---------------------------------------------------------------------------

LLM_REQUEST_DURATION = Histogram(
    "llm_request_duration_seconds",
    "LLM request latency in seconds",
    ["model", "status"],
    buckets=(0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0),
)

LLM_TOKEN_USAGE = Counter(
    "llm_token_usage_total",
    "Total tokens consumed by LLM requests",
    ["model", "token_type"],  # token_type: prompt, completion, total
)

# ---------------------------------------------------------------------------
# Vector search metrics
# ---------------------------------------------------------------------------

VECTOR_SEARCH_DURATION = Histogram(
    "vector_search_duration_seconds",
    "Vector search latency in seconds",
    ["search_type"],  # simple, hybrid, variant
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0),
)

VECTOR_SEARCH_REQUESTS = Counter(
    "vector_search_requests_total",
    "Total vector search requests",
    ["search_type", "status"],  # status: success, error
)

# ---------------------------------------------------------------------------
# Error tracking
# ---------------------------------------------------------------------------

ERROR_COUNTER = Counter(
    "app_errors_total",
    "Application errors by endpoint and error type",
    ["endpoint", "error_type"],
)

# ---------------------------------------------------------------------------
# Request throughput per endpoint
# ---------------------------------------------------------------------------

REQUEST_DURATION = Histogram(
    "app_request_duration_seconds",
    "Request latency by endpoint, method, and status",
    ["endpoint", "method", "status"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0),
)

# ---------------------------------------------------------------------------
# Credit usage
# ---------------------------------------------------------------------------

CREDIT_USAGE_COUNTER = Counter(
    "credit_usage_total",
    "Total credits consumed",
    ["action"],  # action: search, qa, chat, transcription (no user_id: unbounded cardinality)
)

# ---------------------------------------------------------------------------
# Document indexing metrics
# ---------------------------------------------------------------------------

DOCUMENTS_INDEXED = Counter(
    "documents_indexed_total",
    "Total documents indexed",
    ["status"],  # status: success, failed
)

# ---------------------------------------------------------------------------
# Semantic cache metrics
# ---------------------------------------------------------------------------

CACHE_HITS = Counter(
    "semantic_cache_hits_total",
    "Total semantic cache hits",
)

CACHE_MISSES = Counter(
    "semantic_cache_misses_total",
    "Total semantic cache misses",
)

# ---------------------------------------------------------------------------
# Voice transcription metrics
# ---------------------------------------------------------------------------

VOICE_TRANSCRIPTIONS = Counter(
    "voice_transcriptions_total",
    "Total voice transcription requests",
    ["status"],  # status: success, failed
)
