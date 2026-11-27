"""pgvector, база знаний, журнал диалогов ассистента, SHAP и версия модели в решениях

Revision ID: 0003
Revises: 0002
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    # какая версия модели приняла решение, SHAP-вклады признаков и кэш объяснения
    op.add_column("decisions", sa.Column("model_version", sa.Text(), comment="Версия модели из реестра (v1, v2...)"))
    op.add_column("decisions", sa.Column("shap", postgresql.JSONB(), comment="SHAP-вклады признаков (log-odds)"))
    op.add_column("decisions", sa.Column("explanation", postgresql.JSONB(), comment="Готовое объяснение для оператора"))

    # база знаний: фрагменты документов docs/ и их векторы
    op.execute("""
        CREATE TABLE doc_chunks (
            id           bigserial PRIMARY KEY,
            doc_path     text NOT NULL,
            title        text,
            section      text,
            chunk_index  integer NOT NULL,
            content      text NOT NULL,
            content_hash text NOT NULL,
            embed_model  text NOT NULL,
            embedding    vector(768) NOT NULL,
            created_at   timestamptz NOT NULL DEFAULT now(),
            UNIQUE (doc_path, chunk_index)
        )""")
    op.execute("COMMENT ON TABLE doc_chunks IS 'Фрагменты базы знаний docs/ с векторами для поиска top-k'")
    op.execute("CREATE INDEX ix_doc_chunks_embedding ON doc_chunks USING hnsw (embedding vector_cosine_ops)")

    # журнал диалогов ассистента
    op.create_table(
        "assistant_dialogs",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("session_id", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("route", sa.Text()),
        sa.Column("router_source", sa.Text(), comment="llm или heuristic"),
        sa.Column("query_id", sa.Text()),
        sa.Column("params", postgresql.JSONB()),
        sa.Column("answer", sa.Text()),
        sa.Column("answer_source", sa.Text()),
        sa.Column("verified", sa.Boolean()),
        sa.Column("sources", postgresql.JSONB()),
        sa.Column("data", postgresql.JSONB()),
        sa.Column("latency_ms", postgresql.DOUBLE_PRECISION()),
        sa.Column("error", sa.Text()),
        sa.Column("eval_run", sa.Text(), comment="Метка прогона оценки, если вопрос из тестового набора"),
        comment="Журнал диалогов ассистента",
    )
    op.create_index("ix_assistant_dialogs_session", "assistant_dialogs", ["session_id", "created_at"])


def downgrade() -> None:
    op.drop_index("ix_assistant_dialogs_session", table_name="assistant_dialogs")
    op.drop_table("assistant_dialogs")
    op.execute("DROP TABLE IF EXISTS doc_chunks")
    op.drop_column("decisions", "explanation")
    op.drop_column("decisions", "shap")
    op.drop_column("decisions", "model_version")
