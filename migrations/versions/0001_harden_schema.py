"""Create the current schema and safely upgrade legacy prediction logs."""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy import inspect, text

from db.database import metadata

revision = "0001_harden"
down_revision = None
branch_labels = None
depends_on = None


def _upgrade_legacy_predictions(bind) -> None:
    columns = {column["name"] for column in inspect(bind).get_columns("predictions_log")}
    if "run_kind" not in columns:
        op.add_column("predictions_log", sa.Column("run_kind", sa.String(20)))
    if "run_id" not in columns:
        op.add_column("predictions_log", sa.Column("run_id", sa.String(100)))

    bind.execute(text("UPDATE predictions_log SET run_kind = 'legacy' WHERE run_kind IS NULL"))
    bind.execute(text("UPDATE predictions_log SET run_id = 'legacy-migrated' WHERE run_id IS NULL"))
    bind.execute(text("UPDATE predictions_log SET match_id = -id WHERE match_id IS NULL"))
    bind.execute(
        text("UPDATE predictions_log SET model_name = 'legacy-unknown' WHERE model_name IS NULL")
    )
    bind.execute(
        text("UPDATE predictions_log SET model_version = 'legacy' WHERE model_version IS NULL")
    )
    bind.execute(
        text(
            """
            DELETE FROM predictions_log
            WHERE id NOT IN (
                SELECT id FROM (
                    SELECT id,
                           ROW_NUMBER() OVER (
                               PARTITION BY match_id, model_name, model_version, run_kind
                               ORDER BY COALESCE(created_at, '') DESC, id DESC
                           ) AS row_number
                    FROM predictions_log
                ) ranked
                WHERE row_number = 1
            )
            """
        )
    )
    inspector = inspect(bind)
    unique_constraints = {
        constraint["name"] for constraint in inspector.get_unique_constraints("predictions_log")
    }
    check_constraints = {
        constraint["name"] for constraint in inspector.get_check_constraints("predictions_log")
    }
    with op.batch_alter_table("predictions_log") as batch:
        batch.alter_column("match_id", existing_type=sa.Integer(), nullable=False)
        batch.alter_column("model_name", existing_type=sa.String(50), nullable=False)
        batch.alter_column("model_version", existing_type=sa.String(20), nullable=False)
        batch.alter_column("run_kind", existing_type=sa.String(20), nullable=False)
        batch.alter_column("run_id", existing_type=sa.String(100), nullable=False)
        if "uq_prediction_identity" not in unique_constraints:
            batch.create_unique_constraint(
                "uq_prediction_identity",
                ["match_id", "model_name", "model_version", "run_kind"],
            )
        if "ck_prediction_run_kind" not in check_constraints:
            batch.create_check_constraint(
                "ck_prediction_run_kind",
                "run_kind IN ('live', 'backtest', 'demo', 'legacy')",
            )


def _upgrade_legacy_odds(bind) -> None:
    identity = [
        "source",
        "league_key",
        "home_team",
        "away_team",
        "match_date",
        "scraped_at",
    ]
    constraints = {
        constraint["name"] for constraint in inspect(bind).get_unique_constraints("odds")
    }
    if "uq_odds_snapshot" in constraints:
        return
    grouped_columns = ", ".join(identity)
    bind.execute(
        text(
            f"DELETE FROM odds WHERE id NOT IN "
            f"(SELECT MAX(id) FROM odds GROUP BY {grouped_columns})"
        )
    )
    with op.batch_alter_table("odds") as batch:
        batch.create_unique_constraint("uq_odds_snapshot", identity)


def upgrade() -> None:
    bind = op.get_bind()
    legacy_tables = set(inspect(bind).get_table_names())
    metadata.create_all(bind)
    if "predictions_log" in legacy_tables:
        _upgrade_legacy_predictions(bind)
    if "odds" in legacy_tables:
        _upgrade_legacy_odds(bind)


def downgrade() -> None:
    raise RuntimeError("Destructive downgrade is unsupported; restore a database backup")
