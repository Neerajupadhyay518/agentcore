"""initial schema: users, sessions, runs, steps, long-term memory (pgvector)

Revision ID: 0001_initial
Revises:
Create Date: 2026-08-18

Creates the pgvector extension, all tables, btree indexes on the FK/status
columns the app filters on, and an HNSW cosine index on the embedding column
so semantic search stays fast as memory grows.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

EMBEDDING_DIM = 1536

run_status = postgresql.ENUM(
    "queued",
    "running",
    "completed",
    "failed",
    "cancelled",
    name="run_status",
    create_type=False,
)


def upgrade() -> None:
    # pgvector must exist before we create Vector columns.
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    run_status.create(op.get_bind(), checkfirst=True)

    # ── users ──
    op.create_table(
        "users",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("email", sa.String(), nullable=False),
        sa.Column("hashed_password", sa.String(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
        ),
    )
    op.create_index("ix_users_email", "users", ["email"], unique=True)

    # ── agent_sessions ──
    op.create_table(
        "agent_sessions",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column(
            "user_id",
            sa.String(),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("system_prompt", sa.Text(), server_default=""),
        sa.Column(
            "tools_enabled",
            postgresql.ARRAY(sa.String()),
            server_default="{}",
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
        ),
    )
    op.create_index(
        "ix_agent_sessions_user_id", "agent_sessions", ["user_id"]
    )

    # ── agent_runs ──
    op.create_table(
        "agent_runs",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column(
            "session_id",
            sa.String(),
            sa.ForeignKey("agent_sessions.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("user_message", sa.Text(), nullable=False),
        sa.Column("final_answer", sa.Text(), nullable=True),
        sa.Column(
            "status",
            run_status,
            nullable=False,
            server_default="queued",
        ),
        sa.Column("tokens_used", sa.Integer(), server_default="0"),
        sa.Column("celery_task_id", sa.String(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
        ),
    )
    op.create_index("ix_agent_runs_session_id", "agent_runs", ["session_id"])
    op.create_index("ix_agent_runs_status", "agent_runs", ["status"])

    # ── run_steps (append-only) ──
    op.create_table(
        "run_steps",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column(
            "run_id",
            sa.String(),
            sa.ForeignKey("agent_runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("step_type", sa.String()),
        sa.Column(
            "payload",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default="{}",
        ),
        sa.Column(
            "occurred_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
        ),
    )
    op.create_index("ix_run_steps_run_id", "run_steps", ["run_id"])

    # ── long_term_memory (pgvector) ──
    op.create_table(
        "long_term_memory",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column(
            "user_id",
            sa.String(),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("embedding", Vector(EMBEDDING_DIM)),
        sa.Column(
            "source_run_id",
            sa.String(),
            sa.ForeignKey("agent_runs.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
        ),
    )
    op.create_index(
        "ix_long_term_memory_user_id", "long_term_memory", ["user_id"]
    )
    # HNSW index for approximate-nearest-neighbour cosine search. Scales far
    # better than a sequential scan once a user accumulates many memories.
    op.execute(
        "CREATE INDEX ix_long_term_memory_embedding "
        "ON long_term_memory USING hnsw (embedding vector_cosine_ops)"
    )


def downgrade() -> None:
    op.drop_table("long_term_memory")
    op.drop_index("ix_run_steps_run_id", table_name="run_steps")
    op.drop_table("run_steps")
    op.drop_index("ix_agent_runs_status", table_name="agent_runs")
    op.drop_index("ix_agent_runs_session_id", table_name="agent_runs")
    op.drop_table("agent_runs")
    op.drop_index(
        "ix_agent_sessions_user_id", table_name="agent_sessions"
    )
    op.drop_table("agent_sessions")
    op.drop_index("ix_users_email", table_name="users")
    op.drop_table("users")
    run_status.drop(op.get_bind(), checkfirst=True)
