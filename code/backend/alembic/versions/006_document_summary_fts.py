"""Add a GIN index for whole-document summaries."""

from collections.abc import Sequence

from alembic import op

revision: str = "006"
down_revision: str | None = "005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        "ALTER TABLE documents ADD COLUMN summary_tsv tsvector "
        "GENERATED ALWAYS AS (to_tsvector('simple', COALESCE(summary, ''))) STORED"
    )
    op.execute("CREATE INDEX ix_documents_summary_tsv ON documents USING gin (summary_tsv)")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_documents_summary_tsv")
    op.execute("ALTER TABLE documents DROP COLUMN IF EXISTS summary_tsv")
