from hashlib import sha256
from uuid import UUID

from sqlalchemy import Engine, text

from app.api.schemas import ArticleProgress, ArticleSubmission


def submit_article(engine: Engine, source: str | bytes) -> ArticleSubmission:
    if isinstance(source, str):
        source_url, image_bytes, content = source, None, source.encode("utf-8")
    else:
        source_url, image_bytes, content = None, source, source
    article_hash = sha256(content).hexdigest()
    params = {"article_hash": article_hash, "source_url": source_url, "image_bytes": image_bytes}

    with (
        engine.connect().execution_options(isolation_level="READ COMMITTED") as connection,
        connection.begin(),
    ):
        row = connection.execute(text("""
            INSERT INTO articles (article_hash, source_url, image_bytes)
            VALUES (:article_hash, :source_url, :image_bytes)
            ON CONFLICT (article_hash) DO NOTHING
            RETURNING id, status
        """), params).mappings().one_or_none()

        if row is None:
            # A separate statement sees a competing insert that committed while we waited.
            row = connection.execute(text("""
                SELECT submission.id, result.status
                FROM articles AS submission
                JOIN articles AS result ON result.id = COALESCE(submission.duplicate_of, submission.id)
                WHERE submission.article_hash = :article_hash
            """), {"article_hash": article_hash}).mappings().one()
        else:
            connection.execute(text("""
                INSERT INTO outbox (article_id, event_type, payload)
                VALUES (
                    :id,
                    'article.submitted',
                    jsonb_build_object('article_id', CAST(:id AS uuid), 'article_hash', CAST(:article_hash AS text))
                )
            """), {"id": row["id"], "article_hash": article_hash})

        return ArticleSubmission.model_validate(row)


def read_article(engine: Engine, article_id: UUID) -> ArticleProgress | None:
    # The article and its checkpoints must come from the same database snapshot.
    with (
        engine.connect().execution_options(isolation_level="REPEATABLE READ") as connection,
        connection.begin(),
    ):
        article = connection.execute(text("""
            SELECT submission.id, submission.source_url, submission.duplicate_of,
                   result.status, result.resolved_url,
                   result.published_at, result.article_text, reports.summary
            FROM articles AS submission
            JOIN articles AS result ON result.id = COALESCE(submission.duplicate_of, submission.id)
            LEFT JOIN reports ON reports.article_id = result.id
            WHERE submission.id = :article_id
        """), {"article_id": article_id}).mappings().one_or_none()
        if article is None:
            return None

        claims = connection.execute(text("""
            SELECT claims.id AS claim_id, claims.text, claims.source_quote,
                   claims.span_start, claims.span_end, claims.review_status,
                   verdicts.verdict, verdicts.confidence, verdicts.justification,
                   verdicts.k, verdicts.review_reason,
                   COALESCE((
                       SELECT jsonb_agg(jsonb_build_object(
                           'sample_index', samples.sample_index, 'verdict', samples.verdict,
                           'reasoning', samples.reasoning, 'citations', samples.citations
                       ) ORDER BY samples.sample_index)
                       FROM samples WHERE samples.claim_id = claims.id
                   ), '[]'::jsonb) AS votes
            FROM claims
            LEFT JOIN verdicts ON verdicts.claim_id = claims.id
            WHERE claims.article_id = :article_id
            ORDER BY claims.position
        """), {"article_id": article["duplicate_of"] or article["id"]}).mappings().all()

        return ArticleProgress.model_validate({**article, "claims": claims})
