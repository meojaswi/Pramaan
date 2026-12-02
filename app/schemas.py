from datetime import date
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ExtractedClaim(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    text: str
    source_quote: str

    @field_validator("text", "source_quote")
    @classmethod
    def require_text(cls, value: str) -> str:
        if not value:
            raise ValueError("Expected non-blank text")
        return value


class ClaimCandidate(ExtractedClaim):
    kind: Literal["fact", "opinion", "forecast", "hypothetical", "other"]


class ExtractionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claims: list[ClaimCandidate]


class ClaimScreen(BaseModel):
    model_config = ConfigDict(extra="forbid")

    excluded: list[int]


class ArticleClaim(ExtractedClaim):
    claim_id: UUID
    span_start: int | None = None
    span_end: int | None = None


class ArticleClaims(BaseModel):
    claims: list[ArticleClaim]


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
