"""Pydantic request / response models (contract: .trellis/spec/serving/api-guidelines.md)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

MAX_HISTORY_ITEMS = 1000
MAX_JOB_USERS = 100_000


class RecallRequest(BaseModel):
    user_id: str | None = None
    history: list[str] | None = Field(default=None, min_length=1, max_length=MAX_HISTORY_ITEMS)
    k: int = Field(default=50, ge=1)
    exclude_history: bool = True

    @model_validator(mode="after")
    def _need_user_or_history(self) -> RecallRequest:
        if self.user_id is None and self.history is None:
            raise ValueError("one of user_id or history is required")
        return self


class Candidate(BaseModel):
    item_id: str
    item_idx: int
    sid: str
    score: float


class RecallResponse(BaseModel):
    user_id: str | None
    candidates: list[Candidate]
    cache_hit: bool
    latency_ms: float


class JobRequest(BaseModel):
    user_ids: list[str] = Field(min_length=1, max_length=MAX_JOB_USERS)
    k: int = Field(default=50, ge=1)


class JobCreated(BaseModel):
    job_id: str
    status: Literal["queued"] = "queued"


class JobStatus(BaseModel):
    job_id: str
    status: Literal["queued", "running", "succeeded", "failed"]
    total: int
    done: int
    result_path: str | None = None
    error: str | None = None


class EventRequest(BaseModel):
    user_id: str
    item_id: str
    timestamp: int | None = None


class EventResponse(BaseModel):
    accepted: bool
    refresh_scheduled: bool
