"""Store full entity lists on document chunks."""

from alembic import op

revision = "007"
down_revision = "006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '5s'")
    op.execute("ALTER TABLE document_chunks ALTER COLUMN entities TYPE text")


def downgrade() -> None:
    op.execute("SET LOCAL lock_timeout = '5s'")
    op.execute("""
        DO $migration$
        BEGIN
            LOCK TABLE document_chunks IN ACCESS EXCLUSIVE MODE;
            IF EXISTS (
                SELECT 1 FROM document_chunks WHERE char_length(entities) > 255
            ) THEN
                RAISE EXCEPTION 'Cannot downgrade without losing document chunk entities';
            END IF;
            ALTER TABLE document_chunks ALTER COLUMN entities TYPE varchar(255);
        END
        $migration$;
    """)
