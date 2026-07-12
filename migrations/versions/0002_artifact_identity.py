"""Bind forecasts to immutable artifacts and constrain evaluated outcomes."""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy import inspect, text

revision = "0002_artifact_identity"
down_revision = "0001_harden"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = inspect(bind)
    columns = {column["name"] for column in inspector.get_columns("predictions_log")}
    legacy_prediction_columns = {
        "home_team": sa.Column("home_team", sa.String(100)),
        "away_team": sa.Column("away_team", sa.String(100)),
        "match_date": sa.Column("match_date", sa.String(30)),
        "league_key": sa.Column("league_key", sa.String(50)),
        "pred_home_goals": sa.Column("pred_home_goals", sa.Float),
        "pred_away_goals": sa.Column("pred_away_goals", sa.Float),
        "confidence": sa.Column("confidence", sa.Float),
        "features_json": sa.Column("features_json", sa.Text),
    }
    for name, column in legacy_prediction_columns.items():
        if name not in columns:
            op.add_column("predictions_log", column)
    if "artifact_id" not in columns:
        op.add_column("predictions_log", sa.Column("artifact_id", sa.String(100)))

    odds_columns = {column["name"] for column in inspect(bind).get_columns("odds")}
    legacy_odds_columns = {
        "odds_draw": sa.Column("odds_draw", sa.Float),
        "odds_away": sa.Column("odds_away", sa.Float),
        "prob_home": sa.Column("prob_home", sa.Float),
        "prob_draw": sa.Column("prob_draw", sa.Float),
        "prob_away": sa.Column("prob_away", sa.Float),
        "market_overround": sa.Column("market_overround", sa.Float),
    }
    for name, column in legacy_odds_columns.items():
        if name not in odds_columns:
            op.add_column("odds", column)

    bind.execute(
        text(
            """
            UPDATE predictions_log
            SET artifact_id = COALESCE(NULLIF(run_id, ''), 'legacy-artifact-' || id)
            WHERE artifact_id IS NULL OR artifact_id = ''
            """
        )
    )
    bind.execute(
        text(
            """
            UPDATE predictions_log
            SET actual_winner = NULL, correct = NULL
            WHERE actual_winner IS NOT NULL
              AND actual_winner NOT IN ('HOME_TEAM', 'DRAW', 'AWAY_TEAM')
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
        batch.alter_column("artifact_id", existing_type=sa.String(100), nullable=False)
        if "uq_prediction_identity" in unique_constraints:
            batch.drop_constraint("uq_prediction_identity", type_="unique")
        batch.create_unique_constraint(
            "uq_prediction_identity",
            ["match_id", "model_name", "model_version", "run_kind", "artifact_id"],
        )
        if "ck_prediction_actual_winner" not in check_constraints:
            batch.create_check_constraint(
                "ck_prediction_actual_winner",
                "actual_winner IS NULL OR actual_winner IN ('HOME_TEAM', 'DRAW', 'AWAY_TEAM')",
            )


def downgrade() -> None:
    raise RuntimeError("Destructive downgrade is unsupported; restore a database backup")
