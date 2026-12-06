"""User schemas — profile update request and full profile response."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class UserUpdateRequest(BaseModel):
    """Payload for updating the current user profile."""

    full_name: str | None = Field(None, min_length=1, max_length=255, description="Display name")
    email: str | None = Field(None, max_length=255, description="New email address (must be unique)")


class UserProfileResponse(BaseModel):
    """Full user profile returned to the authenticated user."""

    id: str
    email: str
    full_name: str
    role: str
    is_active: bool
    credit_balance: float
    created_at: datetime
    updated_at: datetime
