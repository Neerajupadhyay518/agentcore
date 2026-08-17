"""Agent session / run / step schemas (Pydantic v2)."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator

from app.agent.tools import REGISTRY
from app.models.agent import RunStatus


class SessionCreate(BaseModel):
    name: str = Field(..., min_length=1, examples=["Research Assistant"])
    system_prompt: str = Field(
        default="", examples=["You are a meticulous research assistant."]
    )
    tools_enabled: list[str] = Field(
        default_factory=list,
        examples=[["web_search", "calculator", "remember_fact"]],
    )

    @field_validator("tools_enabled")
    @classmethod
    def _validate_tools(cls, value: list[str]) -> list[str]:
        """Reject any tool name not in the registry with a clear 422 message."""
        unknown = [t for t in value if t not in REGISTRY]
        if unknown:
            raise ValueError(
                f"Unknown tool(s): {unknown}. Valid tools: {sorted(REGISTRY)}"
            )
        return value


class SessionOut(BaseModel):
    id: str
    name: str
    system_prompt: str
    tools_enabled: list[str]
    created_at: datetime

    model_config = {"from_attributes": True}


class RunSummary(BaseModel):
    id: str
    status: RunStatus
    user_message: str
    final_answer: str | None
    created_at: datetime

    model_config = {"from_attributes": True}


class SessionDetail(SessionOut):
    recent_runs: list[RunSummary] = Field(default_factory=list)


class RunRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        examples=["What is 15% of the current population of Dubai, and remember that fact?"],
    )


class RunResponse(BaseModel):
    run_id: str
    status: RunStatus


class RunStatusOut(BaseModel):
    id: str
    status: RunStatus
    tokens_used: int
    step_count: int
    final_answer: str | None
    created_at: datetime


class StepOut(BaseModel):
    id: str
    step_type: str
    payload: dict[str, Any]
    occurred_at: datetime

    model_config = {"from_attributes": True}
