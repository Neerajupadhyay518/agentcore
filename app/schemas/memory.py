"""Long-term memory schemas."""
from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel


class MemoryOut(BaseModel):
    id: str
    content: str
    source_run_id: str | None
    created_at: datetime

    model_config = {"from_attributes": True}


class MemorySearchResult(BaseModel):
    id: str
    content: str
    score: float  # cosine similarity in [-1, 1]; higher = more similar
    created_at: datetime
