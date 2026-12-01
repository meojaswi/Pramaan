from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class Evidence(BaseModel):
    id: str          # "E1", "E2", ...
    url: str
    title: str
    text: str        # exactly what the LLM sees (max 1,500 chars)
    published_at: date | None = None
    credibility_score: float | None = Field(default=None, ge=0, le=1)


class Citation(BaseModel):
    evidence_id: str
    url: str
    snippet: str     # copied word for word from that evidence item


class SampleVerdict(BaseModel):
    verdict: Literal["SUPPORTED", "REFUTED", "UNVERIFIABLE"]
    reasoning: str
    citations: list[Citation]
