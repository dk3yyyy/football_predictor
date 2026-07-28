"""Bind provider identity, probability validity, chronology, and scheduler leases."""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy import inspect, text

revision = "0004_backend_safety"
down_revision = "0003_persistence_invariants"
branch_labels = None
depends_on = None

_SOURCE_TABLES = {
    "matches": (
        "ck_matches_source_nonblank",
        ["match_id", "source"],
        "uq_match_source",
        ["source"],
        [],
    ),
    "xg_stats": (
        "ck_xg_source_nonblank",
        ["source", "league_key", "season", "team_name", "scraped_at"],
        "uq_xg_snapshot",
        ["source", "league_key", "team_name", "scraped_at"],
        ["season"],
    ),
    "possession_stats": (
        "ck_possession_source_nonblank",
        ["source", "league_key", "season", "team_name", "scraped_at"],
        "uq_possession_snapshot",
        ["source", "league_key", "team_name", "scraped_at"],
        ["season"],
    ),
    "defensive_stats": (
        "ck_defensive_source_nonblank",
        ["source", "league_key", "season", "team_name", "scraped_at"],
        "uq_defensive_snapshot",
        ["source", "league_key", "team_name", "scraped_at"],
        ["season"],
    ),
    "injury_reports": (
        "ck_injury_source_nonblank",
        ["source", "team_name", "player_name", "status", "scraped_at"],
        "uq_injury_snapshot",
        ["source", "team_name", "player_name", "status", "scraped_at"],
        [],
    ),
    "odds": (
        "ck_odds_source_nonblank",
        ["source", "league_key", "home_team", "away_team", "match_date", "scraped_at"],
        "uq_odds_snapshot",
        ["source", "league_key", "home_team", "away_team", "match_date", "scraped_at"],
        [],
    ),
}

_PROBABILITY_SQL = """(
    pred_home_win IS NOT NULL AND pred_draw IS NOT NULL AND pred_away_win IS NOT NULL
    AND pred_home_win = pred_home_win AND pred_draw = pred_draw AND pred_away_win = pred_away_win
    AND pred_home_win BETWEEN 0.0 AND 1.0
    AND pred_draw BETWEEN 0.0 AND 1.0
    AND pred_away_win BETWEEN 0.0 AND 1.0
    AND abs((pred_home_win + pred_draw + pred_away_win) - 1.0) <= 0.000001
)"""


def _normalize_source_tables(bind) -> None:
    tables = set(inspect(bind).get_table_names())
    for table_name, (
        check_name,
        identity,
        unique_name,
        string_fields,
        integer_fields,
    ) in _SOURCE_TABLES.items():
        if table_name not in tables:
            continue
        normalized_identity = []
        for field in identity:
            if field in string_fields:
                normalized_identity.append(f"COALESCE(NULLIF(trim({field}), ''), 'legacy-unknown')")
            elif field in integer_fields:
                normalized_identity.append(f"COALESCE({field}, -1)")
            else:
                normalized_identity.append(field)
        bind.execute(
            text(
                f"DELETE FROM {table_name} WHERE id NOT IN "
                f"(SELECT MAX(id) FROM {table_name} "
                f"GROUP BY {', '.join(normalized_identity)})"
            )
        )
        for field in string_fields:
            bind.execute(
                text(
                    f"UPDATE {table_name} SET {field} = 'legacy-unknown' "
                    f"WHERE {field} IS NULL OR length(trim({field})) = 0"
                )
            )
            bind.execute(text(f"UPDATE {table_name} SET {field} = trim({field})"))
        for field in integer_fields:
            bind.execute(text(f"UPDATE {table_name} SET {field} = -1 WHERE {field} IS NULL"))
        grouped = ", ".join(identity)
        bind.execute(
            text(
                f"DELETE FROM {table_name} WHERE id NOT IN "
                f"(SELECT MAX(id) FROM {table_name} GROUP BY {grouped})"
            )
        )
        constraints = {
            item["name"]
            for item in inspect(bind).get_unique_constraints(table_name)
            if item.get("name")
        }
        checks = {
            item["name"]
            for item in inspect(bind).get_check_constraints(table_name)
            if item.get("name")
        }
        current_unique = next(
            (
                tuple(item.get("column_names") or ())
                for item in inspect(bind).get_unique_constraints(table_name)
                if item.get("name") == unique_name
            ),
            (),
        )
        column_types = {
            column["name"]: column["type"] for column in inspect(bind).get_columns(table_name)
        }
        check_sql = " AND ".join(f"length(trim({field})) > 0" for field in string_fields)
        with op.batch_alter_table(table_name) as batch:
            for field in [*string_fields, *integer_fields]:
                batch.alter_column(field, existing_type=column_types[field], nullable=False)
            if check_name not in checks:
                batch.create_check_constraint(check_name, check_sql)
            if current_unique != tuple(identity):
                if unique_name in constraints:
                    batch.drop_constraint(unique_name, type_="unique")
                batch.create_unique_constraint(unique_name, identity)


def _harden_predictions(bind) -> None:
    columns = {column["name"] for column in inspect(bind).get_columns("predictions_log")}
    if "source" not in columns:
        op.add_column("predictions_log", sa.Column("source", sa.String(50)))
    bind.execute(
        text(
            """
            UPDATE predictions_log
            SET source = COALESCE(
                (SELECT MIN(m.source) FROM matches m
                 WHERE m.match_id = predictions_log.match_id
                 HAVING COUNT(DISTINCT m.source) = 1),
                'legacy-unknown'
            )
            WHERE source IS NULL OR length(trim(source)) = 0
            """
        )
    )
    bind.execute(text("UPDATE predictions_log SET source = trim(source)"))
    bind.execute(
        text(
            f"""
            UPDATE predictions_log
            SET run_kind = 'legacy', artifact_id = artifact_id || '-safety-excluded-' || id
            WHERE run_kind <> 'legacy' AND (
                source = 'legacy-unknown'
                OR NOT {_PROBABILITY_SQL}
                OR (run_kind = 'live' AND julianday(feature_data_cutoff) > julianday(created_at))
            )
            """
        )
    )
    bind.execute(
        text(
            """
            DELETE FROM predictions_log
            WHERE id NOT IN (
                SELECT MAX(id) FROM predictions_log
                GROUP BY source, match_id, model_name, model_version, run_kind, artifact_id
            )
            """
        )
    )
    constraints = {
        item["name"]
        for item in inspect(bind).get_unique_constraints("predictions_log")
        if item.get("name")
    }
    checks = {
        item["name"]
        for item in inspect(bind).get_check_constraints("predictions_log")
        if item.get("name")
    }
    with op.batch_alter_table("predictions_log") as batch:
        batch.alter_column("source", existing_type=sa.String(50), nullable=False)
        if "uq_prediction_identity" in constraints:
            batch.drop_constraint("uq_prediction_identity", type_="unique")
        batch.create_unique_constraint(
            "uq_prediction_identity",
            ["source", "match_id", "model_name", "model_version", "run_kind", "artifact_id"],
        )
        if "ck_live_feature_data_cutoff" in checks:
            batch.drop_constraint("ck_live_feature_data_cutoff", type_="check")
        batch.create_check_constraint(
            "ck_live_feature_data_cutoff",
            """run_kind <> 'live' OR (
                feature_data_cutoff IS NOT NULL
                AND datetime(feature_data_cutoff) IS NOT NULL
                AND (substr(feature_data_cutoff, -1) = 'Z'
                     OR substr(feature_data_cutoff, -6) = '+00:00')
                AND julianday(feature_data_cutoff) <= julianday(created_at)
                AND julianday(feature_data_cutoff) < julianday(match_date)
            )""",
        )
        batch.create_check_constraint(
            "ck_prediction_probabilities", f"run_kind = 'legacy' OR {_PROBABILITY_SQL}"
        )
        batch.create_check_constraint("ck_prediction_source_nonblank", "length(trim(source)) > 0")


def upgrade() -> None:
    bind = op.get_bind()
    _normalize_source_tables(bind)
    _harden_predictions(bind)
    if "job_leases" not in inspect(bind).get_table_names():
        op.create_table(
            "job_leases",
            sa.Column("job_name", sa.String(100), primary_key=True),
            sa.Column("owner_id", sa.String(100), nullable=False),
            sa.Column("expires_at", sa.Integer(), nullable=False),
            sa.CheckConstraint("length(trim(owner_id)) > 0", name="ck_job_lease_owner_nonblank"),
        )


def downgrade() -> None:
    raise RuntimeError("Destructive downgrade is unsupported; restore a database backup")
