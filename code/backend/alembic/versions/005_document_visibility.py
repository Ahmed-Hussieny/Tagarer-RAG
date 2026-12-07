"""Add per-document shared/private visibility."""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "005"
down_revision: str | None = "004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | None = None


def upgrade() -> None:
    op.add_column(
        "documents",
        sa.Column("is_shared", sa.Boolean(), nullable=False, server_default=sa.false()),
    )
    op.create_index("ix_documents_is_shared", "documents", ["is_shared"])


def downgrade() -> None:
    op.drop_index("ix_documents_is_shared", table_name="documents")
    op.drop_column("documents", "is_shared")
