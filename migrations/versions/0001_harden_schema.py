"""Create the frozen baseline schema and safely upgrade legacy prediction logs."""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy import inspect, text

revision = "0001_harden"
down_revision = None
branch_labels = None
depends_on = None


# Revision schemas must remain immutable. Future application metadata changes belong in
# later revisions and must not alter the result of replaying this baseline migration.
baseline_metadata = sa.MetaData()

sa.Table(
    "matches",
    baseline_metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("match_id", sa.Integer, nullable=False),
    sa.Column("source", sa.String(50)),
    sa.Column("competition_id", sa.Integer),
    sa.Column("competition_name", sa.String(100)),
    sa.Column("season", sa.Integer),
    sa.Column("matchday", sa.Integer),
    sa.Column("home_team_id", sa.Integer),
    sa.Column("home_team_name", sa.String(100)),
    sa.Column("away_team_id", sa.Integer),
    sa.Column("away_team_name", sa.String(100)),
    sa.Column("utc_date", sa.String(30)),
    sa.Column("status", sa.String(20)),
    sa.Column("stage", sa.String(50)),
    sa.Column("home_goals_ft", sa.Integer),
    sa.Column("away_goals_ft", sa.Integer),
    sa.Column("home_goals_ht", sa.Integer),
    sa.Column("away_goals_ht", sa.Integer),
    sa.Column("winner", sa.String(20)),
    sa.Column("referee", sa.String(100)),
    sa.Column("scraped_at", sa.String(30)),
    sa.UniqueConstraint("match_id", "source", name="uq_match_source"),
)

sa.Table(
    "match_details",
    baseline_metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("match_id", sa.Integer, nullable=False, unique=True),
    sa.Column("lineups", sa.Text),
    sa.Column("goals", sa.Text),
    sa.Column("bookings", sa.Text),
    sa.Column("subs", sa.Text),
    sa.Column("scraped_at", sa.String(30)),
)

sa.Table(
    "standings",
    baseline_metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("league_key", sa.String(50)),
    sa.Column("season", sa.Integer),
    sa.Column("position", sa.Integer),
    sa.Column("team_id", sa.Integer),
    sa.Column("team_name", sa.String(100)),
    sa.Column("played", sa.Integer),
    sa.Column("won", sa.Integer),
    sa.Column("drawn", sa.Integer),
    sa.Column("lost", sa.Integer),
    sa.Column("goals_for", sa.Integer),
    sa.Column("goals_against", sa.Integer),
    sa.Column("goal_diff", sa.Integer),
    sa.Column("points", sa.Integer),
    sa.Column("form", sa.String(20)),
    sa.Column("scraped_at", sa.String(30)),
    sa.UniqueConstraint(
        "league_key", "season", "team_id", "scraped_at", name="uq_standing_snapshot"
    ),
)

sa.Table(
    "teams",
    baseline_metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("team_id", sa.Integer, nullable=False, unique=True),
    sa.Column("name", sa.String(100)),
    sa.Column("short_name", sa.String(50)),
    sa.Column("tla", sa.String(5)),
    sa.Column("crest_url", sa.String(300)),
    sa.Column("venue", sa.String(100)),
    sa.Column("founded", sa.Integer),
    sa.Column("colors", sa.String(100)),
    sa.Column("website", sa.String(200)),
    sa.Column("scraped_at", sa.String(30)),
)

sa.Table(
    "xg_stats",
    baseline_metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("source", sa.String(50)),
    sa.Column("league_key", sa.String(50)),
    sa.Column("season", sa.Integer),
    sa.Column("team_name", sa.String(100)),
    sa.Column("xg", sa.Float),
    sa.Column("npxg", sa.Float),
    sa.Column("xg_per_shot", sa.Float),
    sa.Column("shots", sa.Integer),
    sa.Column("shots_on_tgt", sa.Integer),
    sa.Column("goals", sa.Integer),
    sa.Column("xga", sa.Float),
    sa.Column("npxga", sa.Float),
    sa.Column("goals_ag", sa.Integer),
    sa.Column("shots_ag", sa.Integer),
    sa.Column("xg_diff", sa.Float),
    sa.Column("scraped_at", sa.String(30)),
    sa.UniqueConstraint("league_key", "season", "team_name", "scraped_at", name="uq_xg_snapshot"),
)

sa.Table(
    "possession_stats",
    baseline_metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("source", sa.String(50)),
    sa.Column("league_key", sa.String(50)),
    sa.Column("season", sa.Integer),
    sa.Column("team_name", sa.String(100)),
    sa.Column("possession_pct", sa.Float),
    sa.Column("progressive_passes", sa.Integer),
    sa.Column("progressive_carries", sa.Integer),
    sa.Column("touches_att_third", sa.Integer),
    sa.Column("carries_into_box", sa.Integer),
    sa.Column("scraped_at", sa.String(30)),
)

sa.Table(
    "defensive_stats",
    baseline_metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("source", sa.String(50)),
    sa.Column("league_key", sa.String(50)),
    sa.Column("season", sa.Integer),
    sa.Column("team_name", sa.String(100)),
    sa.Column("tackles", sa.Integer),
    sa.Column("tackles_won", sa.Integer),
    sa.Column("interceptions", sa.Integer),
    sa.Column("blocks", sa.Integer),
    sa.Column("clearances", sa.Integer),
    sa.Column("errors", sa.Integer),
    sa.Column("pressures", sa.Integer),
    sa.Column("pressure_regains", sa.Integer),
    sa.Column("scraped_at", sa.String(30)),
)

sa.Table(
    "injury_reports",
    baseline_metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("team_name", sa.String(100)),
    sa.Column("player_name", sa.String(100)),
    sa.Column("player_id", sa.Integer),
    sa.Column("status", sa.String(30)),
    sa.Column("reason", sa.Text),
    sa.Column("expected_return", sa.String(100)),
    sa.Column("source", sa.String(50)),
    sa.Column("scraped_at", sa.String(30)),
    sa.Index("ix_injury_team_date", "team_name", "scraped_at"),
)

sa.Table(
    "odds",
    baseline_metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("source", sa.String(50)),
    sa.Column("league_key", sa.String(50)),
    sa.Column("home_team", sa.String(100)),
    sa.Column("away_team", sa.String(100)),
    sa.Column("match_date", sa.String(30)),
    sa.Column("odds_home", sa.Float),
    sa.Column("odds_draw", sa.Float),
    sa.Column("odds_away", sa.Float),
    sa.Column("prob_home", sa.Float),
    sa.Column("prob_draw", sa.Float),
    sa.Column("prob_away", sa.Float),
    sa.Column("market_overround", sa.Float),
    sa.Column("scraped_at", sa.String(30)),
    sa.Index("ix_odds_teams_date", "home_team", "away_team", "match_date"),
    sa.UniqueConstraint(
        "source",
        "league_key",
        "home_team",
        "away_team",
        "match_date",
        "scraped_at",
        name="uq_odds_snapshot",
    ),
)

sa.Table(
    "predictions_log",
    baseline_metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("match_id", sa.Integer, nullable=False),
    sa.Column("home_team", sa.String(100)),
    sa.Column("away_team", sa.String(100)),
    sa.Column("match_date", sa.String(30)),
    sa.Column("league_key", sa.String(50)),
    sa.Column("model_name", sa.String(50), nullable=False),
    sa.Column("model_version", sa.String(20), nullable=False),
    sa.Column("run_kind", sa.String(20), nullable=False),
    sa.Column("run_id", sa.String(100), nullable=False),
    sa.Column("pred_home_win", sa.Float),
    sa.Column("pred_draw", sa.Float),
    sa.Column("pred_away_win", sa.Float),
    sa.Column("pred_home_goals", sa.Float),
    sa.Column("pred_away_goals", sa.Float),
    sa.Column("confidence", sa.Float),
    sa.Column("features_json", sa.Text),
    sa.Column("actual_winner", sa.String(20)),
    sa.Column("correct", sa.Boolean),
    sa.Column("created_at", sa.String(30)),
    sa.CheckConstraint(
        "run_kind IN ('live', 'backtest', 'demo', 'legacy')",
        name="ck_prediction_run_kind",
    ),
    sa.UniqueConstraint(
        "match_id",
        "model_name",
        "model_version",
        "run_kind",
        name="uq_prediction_identity",
    ),
)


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
    if {"actual_winner", "correct"} <= columns:
        bind.execute(
            text(
                """
                UPDATE predictions_log AS prediction
                SET actual_winner = COALESCE(
                        prediction.actual_winner,
                        (
                            SELECT evaluated.actual_winner
                            FROM predictions_log AS evaluated
                            WHERE evaluated.match_id = prediction.match_id
                              AND evaluated.model_name = prediction.model_name
                              AND evaluated.model_version = prediction.model_version
                              AND evaluated.run_kind = prediction.run_kind
                              AND evaluated.actual_winner IS NOT NULL
                            ORDER BY (evaluated.correct IS NOT NULL) DESC,
                                     COALESCE(evaluated.created_at, '') DESC,
                                     evaluated.id DESC
                            LIMIT 1
                        )
                    ),
                    correct = COALESCE(
                        prediction.correct,
                        (
                            SELECT evaluated.correct
                            FROM predictions_log AS evaluated
                            WHERE evaluated.match_id = prediction.match_id
                              AND evaluated.model_name = prediction.model_name
                              AND evaluated.model_version = prediction.model_version
                              AND evaluated.run_kind = prediction.run_kind
                              AND evaluated.actual_winner IS NOT NULL
                            ORDER BY (evaluated.correct IS NOT NULL) DESC,
                                     COALESCE(evaluated.created_at, '') DESC,
                                     evaluated.id DESC
                            LIMIT 1
                        )
                    )
                WHERE prediction.actual_winner IS NULL
                """
            )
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
    baseline_metadata.create_all(bind)
    if "predictions_log" in legacy_tables:
        _upgrade_legacy_predictions(bind)
    if "odds" in legacy_tables:
        _upgrade_legacy_odds(bind)


def downgrade() -> None:
    raise RuntimeError("Destructive downgrade is unsupported; restore a database backup")
