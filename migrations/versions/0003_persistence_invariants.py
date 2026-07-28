"""Enforce replay, chronology, index, and feature-cutoff persistence invariants."""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy import inspect, text

revision = "0003_persistence_invariants"
down_revision = "0002_artifact_identity"
branch_labels = None
depends_on = None

_SNAPSHOT_IDENTITIES = {
    "possession_stats": (
        "uq_possession_snapshot",
        ["source", "league_key", "season", "team_name", "scraped_at"],
    ),
    "defensive_stats": (
        "uq_defensive_snapshot",
        ["source", "league_key", "season", "team_name", "scraped_at"],
    ),
    "injury_reports": (
        "uq_injury_snapshot",
        ["source", "team_name", "player_name", "status", "scraped_at"],
    ),
}


def _deduplicate_and_constrain_snapshots(bind) -> None:
    tables = set(inspect(bind).get_table_names())
    for table_name, (constraint_name, identity) in _SNAPSHOT_IDENTITIES.items():
        if table_name not in tables:
            continue
        existing = {
            constraint["name"]
            for constraint in inspect(bind).get_unique_constraints(table_name)
            if constraint.get("name")
        }
        if constraint_name in existing:
            continue
        grouped_columns = ", ".join(identity)
        bind.execute(
            text(
                f"DELETE FROM {table_name} WHERE id NOT IN "
                f"(SELECT MAX(id) FROM {table_name} GROUP BY {grouped_columns})"
            )
        )
        with op.batch_alter_table(table_name) as batch:
            batch.create_unique_constraint(constraint_name, identity)


def _harden_prediction_log(bind) -> None:
    columns = {column["name"] for column in inspect(bind).get_columns("predictions_log")}
    if "feature_data_cutoff" not in columns:
        op.add_column("predictions_log", sa.Column("feature_data_cutoff", sa.String(30)))

    constraints = {
        constraint["name"]
        for constraint in inspect(bind).get_check_constraints("predictions_log")
        if constraint.get("name")
    }
    bind.execute(
        text(
            """
            UPDATE predictions_log
            SET run_kind = 'legacy',
                artifact_id = artifact_id || :legacy_suffix || id
            WHERE run_kind = 'live'
              AND (
                  feature_data_cutoff IS NULL
                  OR datetime(feature_data_cutoff) IS NULL
                  OR NOT (
                      substr(feature_data_cutoff, -1) = 'Z'
                      OR substr(feature_data_cutoff, -6) = '+00:00'
                  )
                  OR match_date IS NULL
                  OR datetime(match_date) IS NULL
                  OR created_at IS NULL
                  OR datetime(created_at) IS NULL
                  OR julianday(created_at) >= julianday(match_date)
                  OR julianday(feature_data_cutoff) >= julianday(match_date)
              )
            """
        ),
        {"legacy_suffix": ":unverified-cutoff-"},
    )
    bind.execute(
        text(
            """
            DELETE FROM predictions_log
            WHERE id NOT IN (
                SELECT MAX(id) FROM predictions_log
                GROUP BY match_id, model_name, model_version, run_kind, artifact_id
            )
            """
        )
    )
    with op.batch_alter_table("predictions_log") as batch:
        if "ck_live_prediction_chronology" not in constraints:
            batch.create_check_constraint(
                "ck_live_prediction_chronology",
                """(
                    run_kind <> 'live' OR (
                        created_at IS NOT NULL
                        AND match_date IS NOT NULL
                        AND datetime(created_at) IS NOT NULL
                        AND datetime(match_date) IS NOT NULL
                        AND (substr(created_at, -1) = 'Z' OR substr(created_at, -6) = '+00:00')
                        AND (substr(match_date, -1) = 'Z' OR substr(match_date, -6) = '+00:00')
                        AND julianday(created_at) < julianday(match_date)
                    )
                )""",
            )
        if "ck_live_feature_data_cutoff" not in constraints:
            batch.create_check_constraint(
                "ck_live_feature_data_cutoff",
                """run_kind <> 'live' OR (
                    feature_data_cutoff IS NOT NULL
                    AND datetime(feature_data_cutoff) IS NOT NULL
                    AND (
                        substr(feature_data_cutoff, -1) = 'Z'
                        OR substr(feature_data_cutoff, -6) = '+00:00'
                    )
                    AND julianday(feature_data_cutoff) < julianday(match_date)
                )""",
            )


def _ensure_required_indexes(bind) -> None:
    expected = {
        "injury_reports": ("ix_injury_team_date", ["team_name", "scraped_at"]),
        "odds": ("ix_odds_teams_date", ["home_team", "away_team", "match_date"]),
    }
    tables = set(inspect(bind).get_table_names())
    for table_name, (index_name, columns) in expected.items():
        if table_name not in tables:
            continue
        indexes = {index["name"] for index in inspect(bind).get_indexes(table_name)}
        if index_name not in indexes:
            op.create_index(index_name, table_name, columns, unique=False)


def upgrade() -> None:
    bind = op.get_bind()
    _deduplicate_and_constrain_snapshots(bind)
    _harden_prediction_log(bind)
    _ensure_required_indexes(bind)


def downgrade() -> None:
    raise RuntimeError("Destructive downgrade is unsupported; restore a database backup")
