"""JWT verification only — tokens are issued by the main Tagarer app.

This service never creates tokens, stores passwords, or holds sessions.
It verifies the shared-secret (HS256) signature and returns the claims.
"""

import jwt
from jwt import PyJWTError

from app.core.config import settings


def decode_token(token: str) -> dict | None:
    """Verify signature + expiry and return claims, or None if invalid."""
    try:
        return jwt.decode(
            token,
            settings.JWT_SECRET_KEY,
            algorithms=[settings.JWT_ALGORITHM],
            options={"require": ["exp", "sub"]},
        )
    except PyJWTError:
        return None
