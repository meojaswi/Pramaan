"""Create the PostgreSQL schema for article verification."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB


revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

_LABELS = "('SUPPORTED', 'REFUTED', 'UNVERIFIABLE')"


def upgrade() -> None:
    op.create_table(
        "articles",
        sa.Column("id", sa.Uuid(), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("article_hash", sa.String(64), nullable=False),
        sa.Column("source_url", sa.Text()),
        sa.Column("image_bytes", sa.LargeBinary()),
        sa.Column("resolved_url", sa.Text()),
        sa.Column("published_at", sa.Date()),
        sa.Column("article_text", sa.Text()),
        sa.Column("content_hash", sa.String(64)),
        sa.Column("duplicate_of", sa.Uuid(), sa.ForeignKey("articles.id")),
        sa.Column("status", sa.Text(), nullable=False, server_default="QUEUED"),
        sa.Column("claimed_by", sa.Text()),
        sa.Column("lease_until", sa.DateTime(timezone=True)),
        sa.Column("lease_token", sa.Uuid()),
        sa.Column("claims_extracted_at", sa.DateTime(timezone=True)),
        sa.Column("attempt_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("last_error", sa.Text()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("article_hash", name="uq_articles_article_hash"),
        sa.CheckConstraint("article_hash ~ '^[0-9a-f]{64}$'", name="ck_articles_article_hash"),
        sa.CheckConstraint("content_hash ~ '^[0-9a-f]{64}$'", name="ck_articles_content_hash"),
        sa.CheckConstraint(
            "(source_url IS NULL) <> (image_bytes IS NULL)", name="ck_articles_one_source",
        ),
        sa.CheckConstraint(
            "status IN ('QUEUED', 'VERIFYING', 'AGGREGATING', 'DONE', 'FAILED', 'DUPLICATE')",
            name="ck_articles_status",
        ),
        sa.CheckConstraint(
            "(status = 'DUPLICATE') = (duplicate_of IS NOT NULL) "
            "AND (duplicate_of IS NULL OR (duplicate_of <> id AND content_hash IS NOT NULL))",
            name="ck_articles_duplicate",
        ),
        sa.CheckConstraint(
            "(claimed_by IS NULL) = (lease_until IS NULL) "
            "AND (claimed_by IS NULL) = (lease_token IS NULL)",
            name="ck_articles_lease",
        ),
        sa.CheckConstraint("attempt_count >= 0", name="ck_articles_attempt_count"),
    )
    op.create_index(
        "uq_articles_original_content_hash", "articles", ["content_hash"], unique=True,
        postgresql_where=sa.text("content_hash IS NOT NULL AND duplicate_of IS NULL"),
    )
    op.create_index(
        "ix_articles_lease_until", "articles", ["lease_until"],
        postgresql_where=sa.text("lease_until IS NOT NULL"),
    )

    op.create_table(
        "claims",
        sa.Column("id", sa.Uuid(), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("article_id", sa.Uuid(), sa.ForeignKey("articles.id", ondelete="CASCADE"), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("source_quote", sa.Text(), nullable=False),
        sa.Column("span_start", sa.Integer()),
        sa.Column("span_end", sa.Integer()),
        sa.Column("review_status", sa.Text(), nullable=False, server_default="NOT_REQUIRED"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("article_id", "position", name="uq_claims_article_position"),
        sa.CheckConstraint("position >= 0", name="ck_claims_position"),
        sa.CheckConstraint(
            "(span_start IS NULL AND span_end IS NULL) OR "
            "(span_start IS NOT NULL AND span_end IS NOT NULL AND span_start >= 0 AND span_end > span_start)",
            name="ck_claims_span",
        ),
        sa.CheckConstraint(
            "review_status IN ('NOT_REQUIRED', 'PENDING', 'CONFIRMED', 'OVERRIDDEN')",
            name="ck_claims_review_status",
        ),
    )
    op.create_index(
        "ix_claims_pending_review", "claims", ["created_at", "id"],
        postgresql_where=sa.text("review_status = 'PENDING'"),
    )

    op.create_table(
        "samples",
        sa.Column("claim_id", sa.Uuid(), sa.ForeignKey("claims.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("sample_index", sa.SmallInteger(), primary_key=True),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("verdict", sa.Text()),
        sa.Column("reasoning", sa.Text()),
        sa.Column("citations", JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("sample_index BETWEEN 0 AND 2", name="ck_samples_index"),
        sa.CheckConstraint(f"verdict IN {_LABELS}", name="ck_samples_verdict"),
        sa.CheckConstraint(
            "(status = 'COMPLETED' AND verdict IS NOT NULL AND reasoning IS NOT NULL) "
            "OR (status = 'FAILED' AND verdict IS NULL)", name="ck_samples_result",
        ),
        sa.CheckConstraint("jsonb_typeof(citations) = 'array'", name="ck_samples_citations"),
    )

    op.create_table(
        "verdicts",
        sa.Column("claim_id", sa.Uuid(), sa.ForeignKey("claims.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("verdict", sa.Text(), nullable=False),
        sa.Column("confidence", sa.Numeric(3, 2), nullable=False),
        sa.Column("justification", sa.Text(), nullable=False),
        sa.Column("k", sa.SmallInteger(), nullable=False),
        sa.Column("review_reason", sa.Text()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint(f"verdict IN {_LABELS}", name="ck_verdicts_verdict"),
        sa.CheckConstraint("confidence BETWEEN 0 AND 1", name="ck_verdicts_confidence"),
        sa.CheckConstraint("k IN (2, 3)", name="ck_verdicts_k"),
        sa.CheckConstraint(
            "review_reason IN ('no_evidence', 'split', 'samples_failed')", name="ck_verdicts_review_reason",
        ),
    )

    op.create_table(
        "reports",
        sa.Column("article_id", sa.Uuid(), sa.ForeignKey("articles.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("generated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )

    op.create_table(
        "outbox",
        sa.Column("id", sa.Uuid(), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("article_id", sa.Uuid(), sa.ForeignKey("articles.id"), nullable=False),
        sa.Column("event_type", sa.Text(), nullable=False),
        sa.Column("payload", JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("available_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("published_at", sa.DateTime(timezone=True)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index(
        "ix_outbox_pending", "outbox", ["available_at", "id"],
        postgresql_where=sa.text("published_at IS NULL"),
    )

    op.create_table(
        "claim_reviews",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("claim_id", sa.Uuid(), sa.ForeignKey("claims.id"), nullable=False),
        sa.Column("reviewer_id", sa.Text(), nullable=False),
        sa.Column("action", sa.Text(), nullable=False),
        sa.Column("previous_verdict", sa.Text(), nullable=False),
        sa.Column("new_verdict", sa.Text(), nullable=False),
        sa.Column("note", sa.Text()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint(f"previous_verdict IN {_LABELS}", name="ck_claim_reviews_previous_verdict"),
        sa.CheckConstraint(f"new_verdict IN {_LABELS}", name="ck_claim_reviews_new_verdict"),
        sa.CheckConstraint(
            "(action = 'CONFIRMED' AND new_verdict = previous_verdict) OR "
            "(action = 'OVERRIDDEN' AND new_verdict <> previous_verdict AND note IS NOT NULL "
            "AND note ~ '[^[:space:]]')",
            name="ck_claim_reviews_action",
        ),
    )
    op.create_index("ix_claim_reviews_claim_id", "claim_reviews", ["claim_id", "id"])


def downgrade() -> None:
    op.drop_table("claim_reviews")
    op.drop_table("outbox")
    op.drop_table("reports")
    op.drop_table("verdicts")
    op.drop_table("samples")
    op.drop_table("claims")
    op.drop_table("articles")
