"""Runs, steps and tickets.

Revision ID: 0001
Revises:
Create Date: 2026-12-08
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

RUN_STATUSES = (
    "'queued', 'running', 'retrying', 'awaiting_approval', 'succeeded', 'failed', 'cancelled'"
)


def _ts(name: str, *, nullable: bool = True, default: bool = False) -> sa.Column:  # type: ignore[type-arg]
    return sa.Column(
        name,
        sa.DateTime(timezone=True),
        nullable=nullable,
        server_default=sa.func.now() if default else None,
    )


def upgrade() -> None:
    op.create_table(
        "runs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("goal", sa.Text(), nullable=False),
        sa.Column("tools", postgresql.JSONB(), nullable=False),
        sa.Column("max_steps", sa.Integer(), nullable=False),
        sa.Column("timeout_seconds", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("model_backend", sa.String(16), nullable=False),
        sa.Column("model", sa.String(128), nullable=False),
        sa.Column("request_config", sa.JSON(), nullable=False),
        sa.Column("system_prompt", sa.Text(), nullable=False),
        sa.Column("tool_definitions", sa.JSON(), nullable=False),
        _ts("created_at", nullable=False, default=True),
        _ts("updated_at", nullable=False, default=True),
        _ts("deadline_at", nullable=False),
        _ts("started_at"),
        _ts("finished_at"),
        _ts("enqueued_at"),
        _ts("retry_at"),
        sa.Column("lease_owner", sa.String(255)),
        _ts("lease_expires_at"),
        _ts("heartbeat_at"),
        sa.Column("cancel_requested", sa.Boolean(), nullable=False),
        sa.Column("steps_used", sa.Integer(), nullable=False),
        sa.Column("executions", sa.Integer(), nullable=False),
        sa.Column("recoveries", sa.Integer(), nullable=False),
        sa.Column("model_retries", sa.Integer(), nullable=False),
        sa.Column("consecutive_model_errors", sa.Integer(), nullable=False),
        sa.Column("input_tokens", sa.BigInteger(), nullable=False),
        sa.Column("output_tokens", sa.BigInteger(), nullable=False),
        sa.Column("cache_creation_input_tokens", sa.BigInteger(), nullable=False),
        sa.Column("cache_read_input_tokens", sa.BigInteger(), nullable=False),
        sa.Column("final_output", sa.Text()),
        sa.Column("last_error", sa.Text()),
        sa.Column("error_code", sa.String(64)),
        sa.Column("error_message", sa.Text()),
        sa.CheckConstraint(f"status IN ({RUN_STATUSES})", name="status_valid"),
    )
    op.create_index("ix_runs_status_lease", "runs", ["status", "lease_expires_at"])

    op.create_table(
        "steps",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column(
            "run_id", sa.Uuid(), sa.ForeignKey("runs.id", ondelete="CASCADE"), nullable=False
        ),
        sa.Column("seq", sa.Integer(), nullable=False),
        sa.Column("kind", sa.String(16), nullable=False),
        _ts("created_at", nullable=False, default=True),
        _ts("updated_at", nullable=False, default=True),
        sa.Column("content", sa.JSON()),
        sa.Column("stop_reason", sa.String(32)),
        sa.Column("usage", postgresql.JSONB()),
        sa.Column("model", sa.String(128)),
        sa.Column("turn_seq", sa.Integer()),
        sa.Column("tool_use_id", sa.String(128)),
        sa.Column("tool_name", sa.String(64)),
        sa.Column("tool_input", sa.JSON()),
        sa.Column("status", sa.String(32)),
        sa.Column("approval", sa.String(16)),
        sa.Column("approval_reason", sa.Text()),
        _ts("decided_at"),
        sa.Column("result_content", sa.Text()),
        sa.Column("is_error", sa.Boolean()),
        sa.Column("attempts", sa.Integer(), nullable=False),
        _ts("started_at"),
        _ts("completed_at"),
        sa.UniqueConstraint("run_id", "seq", name="uq_steps_run_seq"),
        sa.CheckConstraint("kind IN ('model_turn', 'tool_call')", name="kind_valid"),
        sa.CheckConstraint(
            "status IS NULL OR status IN ('pending', 'awaiting_approval', 'running', 'completed')",
            name="status_valid",
        ),
        sa.CheckConstraint(
            "approval IS NULL OR approval IN ('pending', 'approved', 'rejected')",
            name="approval_valid",
        ),
    )
    op.create_index(
        "uq_steps_run_tool_use",
        "steps",
        ["run_id", "tool_use_id"],
        unique=True,
        postgresql_where=sa.text("tool_use_id IS NOT NULL"),
    )

    op.create_table(
        "tickets",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("idempotency_key", sa.String(255), nullable=False, unique=True),
        sa.Column("run_id", sa.Uuid(), sa.ForeignKey("runs.id", ondelete="SET NULL")),
        sa.Column("title", sa.String(200), nullable=False),
        sa.Column("body", sa.Text(), nullable=False),
        sa.Column("priority", sa.String(16), nullable=False),
        _ts("created_at", nullable=False, default=True),
        sa.CheckConstraint("priority IN ('low', 'normal', 'high')", name="priority_valid"),
    )


def downgrade() -> None:
    op.drop_table("tickets")
    op.drop_index("uq_steps_run_tool_use", table_name="steps")
    op.drop_table("steps")
    op.drop_index("ix_runs_status_lease", table_name="runs")
    op.drop_table("runs")
