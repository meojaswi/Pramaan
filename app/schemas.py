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


Label = Literal["SUPPORTED", "REFUTED", "UNVERIFIABLE"]
ReviewReason = Literal["no_evidence", "split", "samples_failed"]


class SampleVerdict(BaseModel):
    verdict: Label
    reasoning: str
    citations: list[Citation]


class Vote(BaseModel):
    sample_index: int = Field(ge=0, le=2)
    verdict: Label | None
    reasoning: str | None = None
    citations: list[Citation] = Field(default_factory=list)


class ClaimResult(BaseModel):
    claim_id: str
    claim_text: str
    verdict: Label
    confidence: float = Field(ge=0, le=1)
    justification: str
    votes: list[Vote]
    k: Literal[2, 3]
    needs_review: bool
    review_reason: ReviewReason | None = None


class ReportClaim(ClaimResult):
    source_quote: str
    span_start: int | None = None
    span_end: int | None = None
    citations: list[Citation]


class VerdictCounts(BaseModel):
    total: int
    supported: int
    refuted: int
    unverifiable: int


class ReportHighlights(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_ids: list[str]


class ArticleReport(BaseModel):
    url: str
    published_at: date | None = None
    article_text: str
    counts: VerdictCounts
    summary: str
    claims: list[ReportClaim]
