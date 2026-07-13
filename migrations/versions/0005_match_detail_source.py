"""Qualify match-detail identity by provider source."""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0005_match_detail_source"
down_revision = "0004_backend_safety"
branch_labels = None
depends_on = None


def _create_match_details_table() -> None:
    op.create_table(
        "match_details",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("match_id", sa.Integer(), nullable=False),
        sa.Column("source", sa.String(50), nullable=False),
        sa.Column("lineups", sa.Text()),
        sa.Column("goals", sa.Text()),
        sa.Column("bookings", sa.Text()),
        sa.Column("subs", sa.Text()),
        sa.Column("scraped_at", sa.String(30)),
        sa.UniqueConstraint("source", "match_id", name="uq_match_detail_source"),
        sa.CheckConstraint("length(trim(source)) > 0", name="ck_match_details_source_nonblank"),
    )


def upgrade() -> None:
    bind = op.get_bind()
    tables = set(sa.inspect(bind).get_table_names())
    if "match_details_0004" not in tables:
        if "match_details" not in tables:
            raise RuntimeError("match_details migration source table is missing")
        op.rename_table("match_details", "match_details_0004")
        tables = set(sa.inspect(bind).get_table_names())
    if "match_details" not in tables:
        _create_match_details_table()

    op.execute(
        """
        INSERT OR IGNORE INTO match_details
            (id, match_id, source, lineups, goals, bookings, subs, scraped_at)
        SELECT
            md.id,
            md.match_id,
            CASE
                WHEN (SELECT COUNT(DISTINCT m.source) FROM matches m
                      WHERE m.match_id = md.match_id) = 1
                THEN (SELECT MIN(m.source) FROM matches m WHERE m.match_id = md.match_id)
                ELSE 'legacy-unknown'
            END,
            md.lineups,
            md.goals,
            md.bookings,
            md.subs,
            md.scraped_at
        FROM match_details_0004 md
        """
    )
    op.drop_table("match_details_0004")


def downgrade() -> None:
    raise RuntimeError("Destructive downgrade is unsupported; restore a database backup")
