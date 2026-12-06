"""FTS leg: stored generated tsvector column + GIN index.

The 003 expression index (to_tsvector('simple', text)) was not used by the
planner for the lexical leg. Querying a stored generated column makes the
indexed expression and the query expression identical by construction.

Revision ID: 004
Revises: 003
Create Date: 2026-10-12
"""

from collections.abc import Sequence

from alembic import op

revision: str = "004"
down_revision: str | None = "003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_document_chunks_fts")
    op.execute(
        "ALTER TABLE document_chunks ADD COLUMN text_tsv tsvector "
        "GENERATED ALWAYS AS (to_tsvector('simple', text)) STORED"
    )
    op.execute("CREATE INDEX ix_document_chunks_text_tsv ON document_chunks USING gin (text_tsv)")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_document_chunks_text_tsv")
    op.execute("ALTER TABLE document_chunks DROP COLUMN IF EXISTS text_tsv")
    op.execute("CREATE INDEX ix_document_chunks_fts ON document_chunks USING gin (to_tsvector('simple', text))")
