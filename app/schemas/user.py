"""User / auth schemas."""
from __future__ import annotations

from pydantic import BaseModel, Field


class UserCreate(BaseModel):
    email: str = Field(..., min_length=3, examples=["ada@example.com"])
    password: str = Field(..., min_length=6, examples=["s3cr3t-pw"])


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class UserOut(BaseModel):
    id: str
    email: str

    model_config = {"from_attributes": True}
