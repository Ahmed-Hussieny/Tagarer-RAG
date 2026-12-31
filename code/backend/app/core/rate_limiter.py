"""Rate limiter shared instance for the entire FastAPI app.

`RATE_LIMIT_ENABLED=false` disables every limit — meant for local load/
stress runs, where per-IP limits would otherwise measure the guardrail
instead of the service. Never disable it in production.
"""

from __future__ import annotations

from fastapi import Request
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.core.config import settings
from app.core.security import decode_token


def caller(request: Request) -> str:
    """One allowance per account: behind the main app's gateway every customer arrives from the same address.

    Only a token with a valid signature names an account. Anything else shares the allowance of its address, so
    made-up tokens do not buy more requests.
    """
    scheme, _, token = request.headers.get("Authorization", "").partition(" ")
    claims = decode_token(token) if scheme.lower() == "bearer" and token else None
    account = claims and (claims.get("sub") or claims.get("user_id"))
    return f"user:{account}" if account else get_remote_address(request)


limiter = Limiter(key_func=caller, enabled=settings.RATE_LIMIT_ENABLED)
