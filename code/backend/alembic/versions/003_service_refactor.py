"""Service refactor: drop local auth storage, add pgvector chunks table.

- Drop local auth: remove sessions table, drop users.password_hash/role.
  Tokens are issued by the main Tagarer app and verified statelessly
  (shared-secret HS256). Roles now come from the JWT `role` claim.
- Drop Qdrant; embeddings move into Postgres via pgvector with a tsvector
  column for lexical recall (real hybrid search).
- Enable the pgvector extension.

Revision ID: 003
Revises: 002
Create Date: 2026-09-25
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op
from app.core.config import settings

revision: str = "003"
down_revision: str | None = "002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Provider-driven width (nomic-embed-text = 768, text-embedding-3-small = 1536).
EMBEDDING_DIMENSIONS = getattr(settings, "EMBEDDING_DIMENSIONS", 768)


def upgrade() -> None:
    # --- Local auth removal -------------------------------------------------
    op.drop_table("sessions")
    op.drop_column("users", "password_hash")
    op.drop_column("users", "role")

    # --- pgvector: enable extension + chunks table --------------------------
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.create_table(
        "document_chunks",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("document_id", sa.String(), sa.ForeignKey("documents.id", ondelete="CASCADE"), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("language", sa.String(8), nullable=False, server_default=""),
        sa.Column("entities", sa.String(255), nullable=True),
        sa.Column("token_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("document_id", "chunk_index", name="uq_document_chunk_index"),
    )
    # pgvector column + indexes (raw SQL — Alembic has no native vector type)
    op.execute(f"ALTER TABLE document_chunks ADD COLUMN embedding vector({EMBEDDING_DIMENSIONS}) NOT NULL")
    op.execute(
        "CREATE INDEX ix_document_chunks_embedding ON document_chunks "
        "USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)"
    )
    # Lexical recall leg: GIN index on tsvector expression ('simple' keeps
    # Arabic working; 'english' would strip Arabic stopwords badly)
    op.execute("CREATE INDEX ix_document_chunks_fts ON document_chunks USING gin (to_tsvector('simple', text))")
    op.create_index("ix_document_chunks_document", "document_chunks", ["document_id"])


def downgrade() -> None:
    op.drop_index("ix_document_chunks_document", table_name="document_chunks")
    op.drop_table("document_chunks")
    op.execute("DROP EXTENSION IF EXISTS vector")
    op.add_column("users", sa.Column("role", sa.String(20), nullable=False, server_default="user"))
    op.add_column("users", sa.Column("password_hash", sa.String(255), nullable=False, server_default="legacy-not-used"))
    op.create_table(
        "sessions",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("user_id", sa.String(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("refresh_token", sa.String(255), nullable=False, unique=True),
        sa.Column("ip_address", sa.String(45), nullable=True),
        sa.Column("user_agent", sa.String(255), nullable=True),
        sa.Column("is_revoked", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )
