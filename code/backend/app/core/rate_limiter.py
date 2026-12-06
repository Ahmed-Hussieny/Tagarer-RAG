"""Rate limiter shared instance for the entire FastAPI app.

`RATE_LIMIT_ENABLED=false` disables every limit — meant for local load/
stress runs, where per-IP limits would otherwise measure the guardrail
instead of the service. Never disable it in production.
"""

from __future__ import annotations

from slowapi import Limiter
from slowapi.util import get_remote_address

from app.core.config import settings

limiter = Limiter(key_func=get_remote_address, enabled=settings.RATE_LIMIT_ENABLED)
