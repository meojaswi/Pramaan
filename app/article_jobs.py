"""PostgreSQL leases and results for the article worker."""

from dataclasses import dataclass
from uuid import UUID, uuid4

from sqlalchemy import Engine, bindparam, text
from sqlalchemy.dialects.postgresql import JSONB

from app.schemas import ArticleReport


LEASE_MINUTES = 30


@dataclass(frozen=True)
class ArticleLease:
    article_id: UUID
    worker_id: str
    token: UUID
    source_url: str


def claim_article(engine: Engine, article_id: UUID, worker_id: str) -> ArticleLease | None:
    token = uuid4()
    with engine.begin() as connection:
        source_url = connection.execute(text("""
            UPDATE articles
            SET claimed_by = :worker_id, lease_token = :token,
                lease_until = clock_timestamp() + (:minutes * INTERVAL '1 minute'),
                status = 'VERIFYING', attempt_count = attempt_count + 1, last_error = NULL
            WHERE id = :article_id AND source_url IS NOT NULL
              AND status IN ('QUEUED', 'VERIFYING', 'AGGREGATING', 'FAILED')
              AND (lease_until IS NULL OR lease_until <= clock_timestamp())
            RETURNING source_url
        """), {"article_id": article_id, "worker_id": worker_id, "token": token,
               "minutes": LEASE_MINUTES}).scalar_one_or_none()

    if source_url is None:
        return None
    return ArticleLease(article_id, worker_id, token, source_url)


def get_article_state(engine: Engine, article_id: UUID) -> tuple[str, bool] | None:
    with engine.connect() as connection:
        row = connection.execute(text("""
            SELECT result.status, result.source_url IS NOT NULL AS has_url
            FROM articles AS submission
            JOIN articles AS result ON result.id = COALESCE(submission.duplicate_of, submission.id)
            WHERE submission.id = :article_id
        """), {"article_id": article_id}).one_or_none()
        return (row.status, row.has_url) if row is not None else None


def save_failure(engine: Engine, lease: ArticleLease, error: str) -> bool:
    with engine.begin() as connection:
        row = connection.execute(text("""
            UPDATE articles
            SET status = 'FAILED', last_error = :error,
                claimed_by = NULL, lease_token = NULL, lease_until = NULL
            WHERE id = :article_id AND claimed_by = :worker_id AND lease_token = :token
              AND lease_until > clock_timestamp()
            RETURNING id
        """), {"article_id": lease.article_id, "worker_id": lease.worker_id,
               "token": lease.token, "error": error}).scalar_one_or_none()
        return row is not None


def save_report(engine: Engine, lease: ArticleLease, report: ArticleReport) -> bool:
    claim_rows, sample_rows, verdict_rows = [], [], []
    for position, claim in enumerate(report.claims):
        claim_id = UUID(claim.claim_id)
        claim_rows.append({
            "id": claim_id, "article_id": lease.article_id, "position": position,
            "text": claim.claim_text, "source_quote": claim.source_quote,
            "span_start": claim.span_start, "span_end": claim.span_end,
            "review_status": "PENDING" if claim.needs_review else "NOT_REQUIRED",
        })
        sample_rows.extend({
            "claim_id": claim_id, "sample_index": vote.sample_index,
            "status": "FAILED" if vote.verdict is None else "COMPLETED",
            "verdict": vote.verdict, "reasoning": vote.reasoning,
            "citations": [citation.model_dump(mode="json") for citation in vote.citations],
        } for vote in claim.votes)
        verdict_rows.append({
            "claim_id": claim_id, "verdict": claim.verdict, "confidence": claim.confidence,
            "justification": claim.justification, "k": claim.k, "review_reason": claim.review_reason,
        })

    with engine.begin() as connection:
        row = connection.execute(text("""
            UPDATE articles
            SET status = 'DONE', article_text = :article_text, published_at = :published_at,
                resolved_url = :resolved_url, claims_extracted_at = clock_timestamp(), last_error = NULL,
                claimed_by = NULL, lease_token = NULL, lease_until = NULL
            WHERE id = :article_id AND claimed_by = :worker_id AND lease_token = :token
              AND lease_until > clock_timestamp()
            RETURNING id
        """), {"article_id": lease.article_id, "worker_id": lease.worker_id, "token": lease.token,
               "article_text": report.article_text, "published_at": report.published_at,
               "resolved_url": report.url}).scalar_one_or_none()
        if row is None:
            return False

        if claim_rows:
            connection.execute(text("""
                INSERT INTO claims (id, article_id, position, text, source_quote, span_start, span_end, review_status)
                VALUES (:id, :article_id, :position, :text, :source_quote, :span_start, :span_end, :review_status)
            """), claim_rows)
            connection.execute(text("""
                INSERT INTO verdicts (claim_id, verdict, confidence, justification, k, review_reason)
                VALUES (:claim_id, :verdict, :confidence, :justification, :k, :review_reason)
            """), verdict_rows)
        if sample_rows:
            connection.execute(text("""
                INSERT INTO samples (claim_id, sample_index, status, verdict, reasoning, citations)
                VALUES (:claim_id, :sample_index, :status, :verdict, :reasoning, :citations)
            """).bindparams(bindparam("citations", type_=JSONB)), sample_rows)
        connection.execute(text("""
            INSERT INTO reports (article_id, summary) VALUES (:article_id, :summary)
        """), {"article_id": lease.article_id, "summary": report.summary})
    return True
