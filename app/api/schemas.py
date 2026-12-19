from datetime import date
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, HttpUrl

from app.schemas import ArticleClaim, Label, ReviewReason, Vote


class UrlSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: HttpUrl


class ArticleSubmission(BaseModel):
    id: UUID
    status: Literal["QUEUED", "VERIFYING", "AGGREGATING", "DONE", "FAILED", "DUPLICATE"]


class ClaimProgress(ArticleClaim):
    verdict: Label | None
    confidence: float | None
    justification: str | None
    k: Literal[2, 3] | None
    review_status: Literal["NOT_REQUIRED", "PENDING", "CONFIRMED", "OVERRIDDEN"]
    review_reason: ReviewReason | None
    votes: list[Vote] = Field(default_factory=list)


class ArticleProgress(ArticleSubmission):
    source_url: str | None
    resolved_url: str | None
    duplicate_of: UUID | None
    published_at: date | None
    article_text: str | None
    summary: str | None
    claims: list[ClaimProgress]
