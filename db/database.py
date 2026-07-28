"""
Database models and storage layer.

Tables:
  - matches         : fixtures + results (core table)
  - match_details   : lineups, goals, bookings, subs
  - standings       : league table snapshots
  - teams           : club metadata
  - xg_stats        : FBref advanced stats per team per season
  - possession_stats
  - defensive_stats
  - injury_reports  : squad availability
  - odds            : pre-match odds + implied probabilities
  - predictions     : model outputs (append-only log)

We use SQLAlchemy Core (not ORM) for lean, fast inserts.
"""

import json
import logging
import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    Float,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    create_engine,
    pool,
    text,
)
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from config.settings import DATABASE_URL

logger = logging.getLogger(__name__)

LIVE_PREDICTION_CHRONOLOGY_SQL = """(
    run_kind <> 'live' OR (
        created_at IS NOT NULL
        AND match_date IS NOT NULL
        AND datetime(created_at) IS NOT NULL
        AND datetime(match_date) IS NOT NULL
        AND (substr(created_at, -1) = 'Z' OR substr(created_at, -6) = '+00:00')
        AND (substr(match_date, -1) = 'Z' OR substr(match_date, -6) = '+00:00')
        AND julianday(created_at) < julianday(match_date)
    )
)"""
VALID_PREDICTION_PROBABILITIES_SQL = """(
    pred_home_win IS NOT NULL AND pred_draw IS NOT NULL AND pred_away_win IS NOT NULL
    AND pred_home_win = pred_home_win AND pred_draw = pred_draw AND pred_away_win = pred_away_win
    AND pred_home_win BETWEEN 0.0 AND 1.0
    AND pred_draw BETWEEN 0.0 AND 1.0
    AND pred_away_win BETWEEN 0.0 AND 1.0
    AND abs((pred_home_win + pred_draw + pred_away_win) - 1.0) <= 0.000001
)"""
VALID_MATCH_OUTCOMES = {"HOME_TEAM", "DRAW", "AWAY_TEAM"}
LeaseFence = tuple[str, str]


def _validate_actual_winner(actual_winner: str) -> None:
    if actual_winner not in VALID_MATCH_OUTCOMES:
        raise ValueError("actual_winner must be HOME_TEAM, DRAW, or AWAY_TEAM")


def _utc_timestamp(value: object) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ValueError
    return parsed


def _validated_probabilities(record: dict) -> list[float]:
    raw = [record.get(field) for field in ("pred_home_win", "pred_draw", "pred_away_win")]
    if any(value is None for value in raw):
        raise ValueError("prediction probabilities must all be present")
    try:
        probabilities = [float(value) for value in raw if value is not None]
    except (TypeError, ValueError):
        raise ValueError("prediction probabilities must be finite numbers") from None
    if not all(
        math.isfinite(value) and 0.0 <= value <= 1.0 for value in probabilities
    ) or not math.isclose(sum(probabilities), 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError("prediction probabilities must be finite, between 0 and 1, and sum to 1")
    return probabilities


def _correctness_for_probabilities(probabilities: list[float], actual_winner: str) -> bool | None:
    maximum = max(probabilities)
    winners = [
        outcome
        for outcome, probability in zip(
            ("HOME_TEAM", "DRAW", "AWAY_TEAM"), probabilities, strict=True
        )
        if probability == maximum
    ]
    return None if len(winners) != 1 else actual_winner == winners[0]


def _derive_correctness(record: dict) -> None:
    probabilities = _validated_probabilities(record)
    actual_winner = record.get("actual_winner")
    if actual_winner is None:
        if record.get("correct") is not None:
            raise ValueError("correct cannot be supplied without actual_winner")
        record["correct"] = None
        return
    _validate_actual_winner(actual_winner)
    record["correct"] = _correctness_for_probabilities(probabilities, actual_winner)


metadata = MetaData()

# ── Table definitions ─────────────────────────────────────────────────────────

matches = Table(
    "matches",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("match_id", Integer, nullable=False),
    Column("source", String(50), nullable=False),
    Column("competition_id", Integer),
    Column("competition_name", String(100)),
    Column("season", Integer),
    Column("matchday", Integer),
    Column("home_team_id", Integer),
    Column("home_team_name", String(100)),
    Column("away_team_id", Integer),
    Column("away_team_name", String(100)),
    Column("utc_date", String(30)),
    Column("status", String(20)),
    Column("stage", String(50)),
    Column("home_goals_ft", Integer),
    Column("away_goals_ft", Integer),
    Column("home_goals_ht", Integer),
    Column("away_goals_ht", Integer),
    Column("winner", String(20)),  # HOME_TEAM / AWAY_TEAM / DRAW
    Column("referee", String(100)),
    Column("scraped_at", String(30)),
    UniqueConstraint("match_id", "source", name="uq_match_source"),
    CheckConstraint("length(trim(source)) > 0", name="ck_matches_source_nonblank"),
)

match_details = Table(
    "match_details",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("match_id", Integer, nullable=False),
    Column("source", String(50), nullable=False),
    Column("lineups", Text),  # JSON
    Column("goals", Text),  # JSON
    Column("bookings", Text),  # JSON
    Column("subs", Text),  # JSON
    Column("scraped_at", String(30)),
    UniqueConstraint("source", "match_id", name="uq_match_detail_source"),
    CheckConstraint("length(trim(source)) > 0", name="ck_match_details_source_nonblank"),
)

standings = Table(
    "standings",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("league_key", String(50)),
    Column("season", Integer),
    Column("position", Integer),
    Column("team_id", Integer),
    Column("team_name", String(100)),
    Column("played", Integer),
    Column("won", Integer),
    Column("drawn", Integer),
    Column("lost", Integer),
    Column("goals_for", Integer),
    Column("goals_against", Integer),
    Column("goal_diff", Integer),
    Column("points", Integer),
    Column("form", String(20)),
    Column("scraped_at", String(30)),
    UniqueConstraint("league_key", "season", "team_id", "scraped_at", name="uq_standing_snapshot"),
)

teams = Table(
    "teams",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("team_id", Integer, nullable=False, unique=True),
    Column("name", String(100)),
    Column("short_name", String(50)),
    Column("tla", String(5)),
    Column("crest_url", String(300)),
    Column("venue", String(100)),
    Column("founded", Integer),
    Column("colors", String(100)),
    Column("website", String(200)),
    Column("scraped_at", String(30)),
)

xg_stats = Table(
    "xg_stats",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("source", String(50), nullable=False),
    Column("league_key", String(50), nullable=False),
    Column("season", Integer, nullable=False),
    Column("team_name", String(100), nullable=False),
    Column("xg", Float),
    Column("npxg", Float),
    Column("xg_per_shot", Float),
    Column("shots", Integer),
    Column("shots_on_tgt", Integer),
    Column("goals", Integer),
    Column("xga", Float),
    Column("npxga", Float),
    Column("goals_ag", Integer),
    Column("shots_ag", Integer),
    Column("xg_diff", Float),
    Column("scraped_at", String(30), nullable=False),
    UniqueConstraint(
        "source", "league_key", "season", "team_name", "scraped_at", name="uq_xg_snapshot"
    ),
    CheckConstraint(
        "length(trim(source)) > 0 AND length(trim(league_key)) > 0 "
        "AND length(trim(team_name)) > 0 AND length(trim(scraped_at)) > 0",
        name="ck_xg_source_nonblank",
    ),
)

possession_stats = Table(
    "possession_stats",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("source", String(50), nullable=False),
    Column("league_key", String(50), nullable=False),
    Column("season", Integer, nullable=False),
    Column("team_name", String(100), nullable=False),
    Column("possession_pct", Float),
    Column("progressive_passes", Integer),
    Column("progressive_carries", Integer),
    Column("touches_att_third", Integer),
    Column("carries_into_box", Integer),
    Column("scraped_at", String(30), nullable=False),
    UniqueConstraint(
        "source",
        "league_key",
        "season",
        "team_name",
        "scraped_at",
        name="uq_possession_snapshot",
    ),
    CheckConstraint(
        "length(trim(source)) > 0 AND length(trim(league_key)) > 0 "
        "AND length(trim(team_name)) > 0 AND length(trim(scraped_at)) > 0",
        name="ck_possession_source_nonblank",
    ),
)

defensive_stats = Table(
    "defensive_stats",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("source", String(50), nullable=False),
    Column("league_key", String(50), nullable=False),
    Column("season", Integer, nullable=False),
    Column("team_name", String(100), nullable=False),
    Column("tackles", Integer),
    Column("tackles_won", Integer),
    Column("interceptions", Integer),
    Column("blocks", Integer),
    Column("clearances", Integer),
    Column("errors", Integer),
    Column("pressures", Integer),
    Column("pressure_regains", Integer),
    Column("scraped_at", String(30), nullable=False),
    UniqueConstraint(
        "source",
        "league_key",
        "season",
        "team_name",
        "scraped_at",
        name="uq_defensive_snapshot",
    ),
    CheckConstraint(
        "length(trim(source)) > 0 AND length(trim(league_key)) > 0 "
        "AND length(trim(team_name)) > 0 AND length(trim(scraped_at)) > 0",
        name="ck_defensive_source_nonblank",
    ),
)

injury_reports = Table(
    "injury_reports",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("team_name", String(100), nullable=False),
    Column("player_name", String(100), nullable=False),
    Column("player_id", Integer),
    Column("status", String(30), nullable=False),  # injured / suspended / doubt
    Column("reason", Text),
    Column("expected_return", String(100)),
    Column("source", String(50), nullable=False),
    Column("scraped_at", String(30), nullable=False),
    Index("ix_injury_team_date", "team_name", "scraped_at"),
    UniqueConstraint(
        "source",
        "team_name",
        "player_name",
        "status",
        "scraped_at",
        name="uq_injury_snapshot",
    ),
    CheckConstraint(
        "length(trim(source)) > 0 AND length(trim(team_name)) > 0 "
        "AND length(trim(player_name)) > 0 AND length(trim(status)) > 0 "
        "AND length(trim(scraped_at)) > 0",
        name="ck_injury_source_nonblank",
    ),
)

odds_table = Table(
    "odds",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("source", String(50), nullable=False),
    Column("league_key", String(50), nullable=False),
    Column("home_team", String(100), nullable=False),
    Column("away_team", String(100), nullable=False),
    Column("match_date", String(30), nullable=False),
    Column("odds_home", Float),
    Column("odds_draw", Float),
    Column("odds_away", Float),
    Column("prob_home", Float),
    Column("prob_draw", Float),
    Column("prob_away", Float),
    Column("market_overround", Float),
    Column("scraped_at", String(30), nullable=False),
    Index("ix_odds_teams_date", "home_team", "away_team", "match_date"),
    UniqueConstraint(
        "source",
        "league_key",
        "home_team",
        "away_team",
        "match_date",
        "scraped_at",
        name="uq_odds_snapshot",
    ),
    CheckConstraint(
        "length(trim(source)) > 0 AND length(trim(league_key)) > 0 "
        "AND length(trim(home_team)) > 0 AND length(trim(away_team)) > 0 "
        "AND length(trim(match_date)) > 0 AND length(trim(scraped_at)) > 0",
        name="ck_odds_source_nonblank",
    ),
)

predictions_log = Table(
    "predictions_log",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("match_id", Integer, nullable=False),
    Column("source", String(50), nullable=False),
    Column("home_team", String(100)),
    Column("away_team", String(100)),
    Column("match_date", String(30)),
    Column("league_key", String(50)),
    Column("model_name", String(50), nullable=False),
    Column("model_version", String(20), nullable=False),
    Column("run_kind", String(20), nullable=False),
    Column("run_id", String(100), nullable=False),
    Column("artifact_id", String(100), nullable=False),
    Column("feature_data_cutoff", String(30)),
    Column("pred_home_win", Float),
    Column("pred_draw", Float),
    Column("pred_away_win", Float),
    Column("pred_home_goals", Float),
    Column("pred_away_goals", Float),
    Column("confidence", Float),
    Column("features_json", Text),  # snapshot of features used
    Column("actual_winner", String(20)),  # filled in after match
    Column("correct", Boolean),  # filled in after match
    Column("created_at", String(30)),
    CheckConstraint(
        "run_kind IN ('live', 'backtest', 'demo', 'legacy')",
        name="ck_prediction_run_kind",
    ),
    CheckConstraint(
        "actual_winner IS NULL OR actual_winner IN ('HOME_TEAM', 'DRAW', 'AWAY_TEAM')",
        name="ck_prediction_actual_winner",
    ),
    CheckConstraint(LIVE_PREDICTION_CHRONOLOGY_SQL, name="ck_live_prediction_chronology"),
    CheckConstraint(
        "run_kind <> 'live' OR (feature_data_cutoff IS NOT NULL "
        "AND datetime(feature_data_cutoff) IS NOT NULL "
        "AND (substr(feature_data_cutoff, -1) = 'Z' "
        "OR substr(feature_data_cutoff, -6) = '+00:00') "
        "AND julianday(feature_data_cutoff) <= julianday(created_at) "
        "AND julianday(feature_data_cutoff) < julianday(match_date))",
        name="ck_live_feature_data_cutoff",
    ),
    CheckConstraint(
        f"run_kind = 'legacy' OR {VALID_PREDICTION_PROBABILITIES_SQL}",
        name="ck_prediction_probabilities",
    ),
    CheckConstraint("length(trim(source)) > 0", name="ck_prediction_source_nonblank"),
    UniqueConstraint(
        "source",
        "match_id",
        "model_name",
        "model_version",
        "run_kind",
        "artifact_id",
        name="uq_prediction_identity",
    ),
)

job_leases = Table(
    "job_leases",
    metadata,
    Column("job_name", String(100), primary_key=True),
    Column("owner_id", String(100), nullable=False),
    Column("expires_at", Integer, nullable=False),
    CheckConstraint("length(trim(owner_id)) > 0", name="ck_job_lease_owner_nonblank"),
)


# ── Database engine and init ──────────────────────────────────────────────────


class Database:
    """Thin wrapper around SQLAlchemy engine for upsert/insert operations."""

    def __init__(self, url: str = DATABASE_URL):
        connect_args = {"timeout": 30} if url.startswith("sqlite") else {}
        pool_class = pool.NullPool if url.startswith("sqlite") else None
        self.engine = create_engine(
            url,
            echo=False,
            future=True,
            connect_args=connect_args,
            poolclass=pool_class,
        )

    # ── Generic upsert ────────────────────────────────────────────────────────

    def upsert_matches(self, records: list[dict], *, lease_fence: LeaseFence | None = None) -> int:
        """Insert or update matches (keyed on match_id + source)."""
        return self._upsert(
            matches,
            self._normalize_identity(records, ["match_id", "source"]),
            conflict_cols=["match_id", "source"],
            lease_fence=lease_fence,
        )

    def upsert_standings(self, records: list[dict]) -> int:
        return self._upsert(
            standings,
            records,
            conflict_cols=["league_key", "season", "team_id", "scraped_at"],
        )

    def upsert_teams(self, records: list[dict]) -> int:
        return self._upsert(teams, records, conflict_cols=["team_id"])

    def insert_match_details(self, record: dict, *, lease_fence: LeaseFence | None = None) -> int:
        """Serialise JSON fields and insert."""
        row = self._normalize_identity([record], ["source", "match_id"])[0]
        for field in ("lineups", "goals", "bookings", "subs"):
            if isinstance(row.get(field), (dict, list)):
                row[field] = json.dumps(row[field])
        return self._upsert(
            match_details,
            [row],
            conflict_cols=["source", "match_id"],
            lease_fence=lease_fence,
        )

    def insert_xg_stats(self, records: list[dict]) -> int:
        return self._upsert(
            xg_stats,
            self._normalize_identity(
                records, ["source", "league_key", "season", "team_name", "scraped_at"]
            ),
            conflict_cols=["source", "league_key", "season", "team_name", "scraped_at"],
        )

    def insert_possession_stats(self, records: list[dict]) -> int:
        return self._upsert(
            possession_stats,
            self._normalize_identity(
                records, ["source", "league_key", "season", "team_name", "scraped_at"]
            ),
            conflict_cols=["source", "league_key", "season", "team_name", "scraped_at"],
        )

    def insert_defensive_stats(self, records: list[dict]) -> int:
        return self._upsert(
            defensive_stats,
            self._normalize_identity(
                records, ["source", "league_key", "season", "team_name", "scraped_at"]
            ),
            conflict_cols=["source", "league_key", "season", "team_name", "scraped_at"],
        )

    def insert_injuries(self, records: list[dict], *, lease_fence: LeaseFence | None = None) -> int:
        return self._upsert(
            injury_reports,
            self._normalize_identity(
                records, ["source", "team_name", "player_name", "status", "scraped_at"]
            ),
            conflict_cols=["source", "team_name", "player_name", "status", "scraped_at"],
            lease_fence=lease_fence,
        )

    def insert_squad_stats(
        self, stats: dict[str, list[dict]], *, lease_fence: LeaseFence | None = None
    ) -> int:
        """Atomically persist one xG/possession/defense scrape snapshot."""
        groups = (
            (
                xg_stats,
                stats.get("xg", []),
                ["source", "league_key", "season", "team_name", "scraped_at"],
            ),
            (
                possession_stats,
                stats.get("possession", []),
                ["source", "league_key", "season", "team_name", "scraped_at"],
            ),
            (
                defensive_stats,
                stats.get("defense", []),
                ["source", "league_key", "season", "team_name", "scraped_at"],
            ),
        )
        written = 0
        with self._write_transaction(lease_fence) as conn:
            for table, records, conflict_cols in groups:
                written += self._upsert_connection(
                    conn, table, self._normalize_identity(records, conflict_cols), conflict_cols
                )
        return written

    def insert_odds(self, records: list[dict], *, lease_fence: LeaseFence | None = None) -> int:
        return self._upsert(
            odds_table,
            self._normalize_identity(
                records,
                [
                    "source",
                    "league_key",
                    "home_team",
                    "away_team",
                    "match_date",
                    "scraped_at",
                ],
            ),
            conflict_cols=[
                "source",
                "league_key",
                "home_team",
                "away_team",
                "match_date",
                "scraped_at",
            ],
            lease_fence=lease_fence,
        )

    def _prepare_prediction(self, record: dict) -> dict:
        record = {**record}
        required = (
            "match_id",
            "source",
            "model_name",
            "model_version",
            "run_kind",
            "run_id",
            "artifact_id",
        )
        missing = [field for field in required if record.get(field) in (None, "")]
        if missing:
            raise ValueError(f"prediction identity is missing required fields: {missing}")
        string_identity_fields = ("source", "model_name", "model_version", "run_id", "artifact_id")
        invalid = [
            field
            for field in string_identity_fields
            if not isinstance(record[field], str) or not record[field].strip()
        ]
        if invalid:
            raise ValueError(f"prediction identity fields must be non-blank strings: {invalid}")
        record["source"] = record["source"].strip()
        if not isinstance(record["run_kind"], str) or record["run_kind"] not in {
            "live",
            "backtest",
            "demo",
            "legacy",
        }:
            raise ValueError("run_kind must be live, backtest, demo, or legacy")
        record.setdefault("created_at", datetime.now(timezone.utc).isoformat())
        if record["run_kind"] == "live":
            try:
                created_at = _utc_timestamp(record.get("created_at"))
                match_date = _utc_timestamp(record.get("match_date"))
            except (TypeError, ValueError):
                raise ValueError(
                    "live prediction created_at and match_date must be valid UTC timestamps "
                    "with created_at strictly before kickoff"
                ) from None
            if created_at >= match_date:
                raise ValueError(
                    "live prediction created_at and match_date must be valid UTC timestamps "
                    "with created_at strictly before kickoff"
                )
            try:
                feature_data_cutoff = _utc_timestamp(record.get("feature_data_cutoff"))
            except (TypeError, ValueError):
                raise ValueError(
                    "live prediction feature_data_cutoff must be a valid UTC timestamp before kickoff"
                ) from None
            if feature_data_cutoff >= match_date:
                raise ValueError(
                    "live prediction feature_data_cutoff must be a valid UTC timestamp before kickoff"
                )
            if feature_data_cutoff > created_at:
                raise ValueError(
                    "live prediction feature_data_cutoff must be no later than created_at"
                )
        _derive_correctness(record)
        if isinstance(record.get("features_json"), dict):
            record["features_json"] = json.dumps(record["features_json"])
        return self._filter_cols(predictions_log, record)

    def log_prediction(self, record: dict, *, lease_fence: LeaseFence | None = None) -> int:
        """Transactionally upsert one prediction and return its stable database ID."""
        return self.log_predictions([record], lease_fence=lease_fence)[0]

    def log_predictions(
        self, records: list[dict], *, lease_fence: LeaseFence | None = None
    ) -> list[int]:
        """Atomically insert a batch while preserving the first accepted forecast payload."""
        if not records:
            return []
        clean_records = [self._prepare_prediction(record) for record in records]
        identity_fields = (
            "source",
            "match_id",
            "model_name",
            "model_version",
            "run_kind",
            "artifact_id",
        )
        prediction_ids: list[int] = []
        with self._write_transaction(lease_fence) as conn:
            for clean in clean_records:
                identity = {field: clean[field] for field in identity_fields}
                existing = (
                    conn.execute(
                        text(
                            """
                        SELECT feature_data_cutoff FROM predictions_log
                        WHERE source = :source AND match_id = :match_id AND model_name = :model_name
                          AND model_version = :model_version AND run_kind = :run_kind
                          AND artifact_id = :artifact_id
                        """
                        ),
                        identity,
                    )
                    .mappings()
                    .one_or_none()
                )
                if existing is not None and existing["feature_data_cutoff"] != clean.get(
                    "feature_data_cutoff"
                ):
                    raise ValueError(
                        "feature_data_cutoff differs from the existing prediction identity"
                    )
                stmt = (
                    sqlite_insert(predictions_log)
                    .values(clean)
                    .on_conflict_do_nothing(index_elements=list(identity_fields))
                )
                conn.execute(stmt)
                prediction_id = conn.execute(
                    text(
                        """
                        SELECT id FROM predictions_log
                        WHERE source = :source AND match_id = :match_id
                          AND model_name = :model_name
                          AND model_version = :model_version
                          AND run_kind = :run_kind
                          AND artifact_id = :artifact_id
                        """
                    ),
                    identity,
                ).scalar_one()
                prediction_ids.append(int(prediction_id))
        return prediction_ids

    def update_prediction_result(self, prediction_id: int, actual_winner: str):
        """Fill in actual result after a match finishes."""
        _validate_actual_winner(actual_winner)
        with self.engine.begin() as conn:
            pred = conn.execute(
                text(
                    "SELECT pred_home_win, pred_draw, pred_away_win FROM predictions_log WHERE id = :id"
                ),
                {"id": prediction_id},
            ).fetchone()

            if not pred:
                return

            correct = _correctness_for_probabilities(
                [float(pred[0]), float(pred[1]), float(pred[2])], actual_winner
            )
            conn.execute(
                text("UPDATE predictions_log SET actual_winner=:w, correct=:c WHERE id=:id"),
                {"w": actual_winner, "c": correct, "id": prediction_id},
            )

    def update_predictions_for_match(self, source: str, match_id: int, actual_winner: str) -> None:
        """Batch update all predictions for a match with the actual result."""
        _validate_actual_winner(actual_winner)
        source = self._normalize_source(source)
        with self.engine.begin() as conn:
            self._reconcile_result_connection(conn, source, match_id, actual_winner)

    def _reconcile_result_connection(
        self, conn, source: str, match_id: int, actual_winner: str
    ) -> None:
        rows = conn.execute(
            text(
                "SELECT id, pred_home_win, pred_draw, pred_away_win FROM predictions_log "
                "WHERE source = :source AND match_id = :mid AND actual_winner IS NULL"
            ),
            {"source": source, "mid": match_id},
        ).fetchall()
        for row_id, ph, pd, pa in rows:
            correct = _correctness_for_probabilities(
                [float(ph), float(pd), float(pa)], actual_winner
            )
            conn.execute(
                text("UPDATE predictions_log SET actual_winner=:w, correct=:c WHERE id=:id"),
                {"w": actual_winner, "c": correct, "id": row_id},
            )

    def persist_results_and_reconcile(
        self, records: list[dict], *, lease_fence: LeaseFence | None = None
    ) -> int:
        """Atomically persist provider-scoped results and evaluate matching forecasts."""
        clean = self._normalize_identity(records, ["match_id", "source"])
        for record in clean:
            winner = record.get("winner")
            if winner is not None:
                _validate_actual_winner(winner)
        with self._write_transaction(lease_fence) as conn:
            written = self._upsert_connection(conn, matches, clean, ["match_id", "source"])
            for record in clean:
                winner = record.get("winner")
                if winner is not None:
                    self._reconcile_result_connection(
                        conn, record["source"], record["match_id"], winner
                    )
        return written

    def acquire_job_lease(
        self,
        job_name: str,
        owner_id: str,
        *,
        ttl_seconds: int,
        now_epoch: int | None = None,
    ) -> bool:
        """Acquire or renew an expiring database lease without stealing a live owner."""
        if not job_name.strip() or not owner_id.strip() or ttl_seconds < 1:
            raise ValueError("job lease requires non-blank identity and a positive TTL")
        now = int(time.time()) if now_epoch is None else now_epoch
        expires = now + ttl_seconds
        with self.engine.begin() as conn:
            result = conn.execute(
                text(
                    """
                    INSERT INTO job_leases (job_name, owner_id, expires_at)
                    VALUES (:job_name, :owner_id, :expires_at)
                    ON CONFLICT(job_name) DO UPDATE SET
                        owner_id = excluded.owner_id,
                        expires_at = excluded.expires_at
                    WHERE job_leases.expires_at < :now OR job_leases.owner_id = :owner_id
                    """
                ),
                {
                    "job_name": job_name,
                    "owner_id": owner_id,
                    "expires_at": expires,
                    "now": now,
                },
            )
        return result.rowcount == 1

    def release_job_lease(self, job_name: str, owner_id: str) -> bool:
        with self.engine.begin() as conn:
            result = conn.execute(
                text("DELETE FROM job_leases WHERE job_name=:job_name AND owner_id=:owner_id"),
                {"job_name": job_name, "owner_id": owner_id},
            )
        return result.rowcount == 1

    def renew_job_lease(
        self,
        job_name: str,
        owner_id: str,
        *,
        ttl_seconds: int,
        now_epoch: int | None = None,
    ) -> bool:
        """Extend a lease only while its current owner still holds it."""
        if not job_name.strip() or not owner_id.strip() or ttl_seconds < 1:
            raise ValueError("job lease requires non-blank identity and a positive TTL")
        now = int(time.time()) if now_epoch is None else now_epoch
        with self.engine.begin() as conn:
            result = conn.execute(
                text(
                    """
                    UPDATE job_leases
                    SET expires_at=:expires_at
                    WHERE job_name=:job_name AND owner_id=:owner_id
                    """
                ),
                {
                    "job_name": job_name,
                    "owner_id": owner_id,
                    "expires_at": now + ttl_seconds,
                },
            )
        return result.rowcount == 1

    def owns_job_lease(
        self,
        job_name: str,
        owner_id: str,
        *,
        now_epoch: int | None = None,
    ) -> bool:
        """Confirm that an unexpired lease still belongs to the expected owner."""
        now = int(time.time()) if now_epoch is None else now_epoch
        with self.engine.connect() as conn:
            return (
                conn.execute(
                    text(
                        "SELECT 1 FROM job_leases "
                        "WHERE job_name=:job_name AND owner_id=:owner_id AND expires_at >= :now"
                    ),
                    {"job_name": job_name, "owner_id": owner_id, "now": now},
                ).scalar_one_or_none()
                is not None
            )

    # ── Query helpers ─────────────────────────────────────────────────────────

    def get_recent_matches(self, team_name: str, n: int = 10) -> list[dict]:
        """Last N completed matches for a team (home or away)."""
        with self.engine.connect() as conn:
            rows = conn.execute(
                text("""
                SELECT * FROM matches
                WHERE (home_team_name = :team OR away_team_name = :team)
                  AND status = 'FINISHED'
                ORDER BY utc_date DESC
                LIMIT :n
            """),
                {"team": team_name, "n": n},
            ).fetchall()
        return [dict(r._mapping) for r in rows]

    def get_head_to_head(self, home: str, away: str, n: int = 10) -> list[dict]:
        """Historical H2H between two teams."""
        with self.engine.connect() as conn:
            rows = conn.execute(
                text("""
                SELECT * FROM matches
                WHERE ((home_team_name = :home AND away_team_name = :away)
                    OR (home_team_name = :away AND away_team_name = :home))
                  AND status = 'FINISHED'
                ORDER BY utc_date DESC
                LIMIT :n
            """),
                {"home": home, "away": away, "n": n},
            ).fetchall()
        return [dict(r._mapping) for r in rows]

    def get_latest_xg(self, team_name: str, league_key: str) -> Optional[dict]:
        """Most recent xG stats snapshot for a team."""
        with self.engine.connect() as conn:
            row = conn.execute(
                text("""
                SELECT * FROM xg_stats
                WHERE team_name = :team AND league_key = :league
                ORDER BY scraped_at DESC LIMIT 1
            """),
                {"team": team_name, "league": league_key},
            ).fetchone()
        return dict(row._mapping) if row else None

    def get_current_injuries(self, team_name: str) -> list[dict]:
        """Latest injury report entries for a team."""
        with self.engine.connect() as conn:
            rows = conn.execute(
                text("""
                SELECT * FROM injury_reports
                WHERE team_name = :team
                ORDER BY scraped_at DESC LIMIT 30
            """),
                {"team": team_name},
            ).fetchall()
        return [dict(r._mapping) for r in rows]

    def get_prediction_accuracy(
        self, model_name: str, model_version: str, artifact_id: str, run_kind: str = "live"
    ) -> dict:
        """Rolling accuracy stats for one immutable artifact and run kind."""
        with self.engine.connect() as conn:
            row = conn.execute(
                text(f"""
                SELECT
                    COUNT(*)                          AS total,
                    SUM(CASE WHEN correct THEN 1 ELSE 0 END) AS correct,
                    ROUND(AVG(CASE WHEN correct THEN 1.0 ELSE 0.0 END) * 100, 2) AS accuracy_pct
                FROM predictions_log
                WHERE model_name = :m
                  AND model_version = :model_version
                  AND artifact_id = :artifact_id
                  AND run_kind = :run_kind
                  AND {LIVE_PREDICTION_CHRONOLOGY_SQL}
                  AND actual_winner IN ('HOME_TEAM', 'DRAW', 'AWAY_TEAM')
                  AND actual_winner IS NOT NULL
                  AND correct IS NOT NULL
            """),
                {
                    "m": model_name,
                    "model_version": model_version,
                    "artifact_id": artifact_id,
                    "run_kind": run_kind,
                },
            ).fetchone()
        return dict(row._mapping) if row else {}

    # ── Internal helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _normalize_source(value: object) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("source must be a non-blank string")
        return value.strip()

    @classmethod
    def _normalize_sources(cls, records: list[dict]) -> list[dict]:
        return cls._normalize_identity(records, ["source"])

    @classmethod
    def _normalize_identity(cls, records: list[dict], fields: list[str]) -> list[dict]:
        numeric_fields = {"match_id", "season"}
        clean_records: list[dict] = []
        for record in records:
            clean = {**record}
            invalid: list[str] = []
            for field in fields:
                value = clean.get(field)
                if field in numeric_fields:
                    if value is None or isinstance(value, bool) or not isinstance(value, int):
                        invalid.append(field)
                elif not isinstance(value, str) or not value.strip():
                    invalid.append(field)
                else:
                    clean[field] = value.strip()
            if invalid:
                raise ValueError(f"identity fields are missing or invalid: {invalid}")
            clean_records.append(clean)
        return clean_records

    @contextmanager
    def _write_transaction(self, lease_fence: LeaseFence | None = None) -> Iterator[Any]:
        """Hold the lease row lock while validating ownership and writing."""
        with self.engine.begin() as conn:
            if lease_fence is not None:
                job_name, owner_id = lease_fence
                if not job_name.strip() or not owner_id.strip():
                    raise ValueError("job lease fence requires non-blank identity")
                result = conn.execute(
                    text(
                        "UPDATE job_leases SET expires_at=expires_at "
                        "WHERE job_name=:job_name AND owner_id=:owner_id AND expires_at >= :now"
                    ),
                    {"job_name": job_name, "owner_id": owner_id, "now": int(time.time())},
                )
                if result.rowcount != 1:
                    raise RuntimeError("job lease ownership lost")
            yield conn

    def _upsert(
        self,
        table: Table,
        records: list[dict],
        conflict_cols: list[str],
        *,
        lease_fence: LeaseFence | None = None,
    ) -> int:
        if not records:
            return 0
        with self._write_transaction(lease_fence) as conn:
            return self._upsert_connection(conn, table, records, conflict_cols)

    def _upsert_connection(
        self, conn, table: Table, records: list[dict], conflict_cols: list[str]
    ) -> int:
        if not records:
            return 0
        clean = [self._filter_cols(table, r) for r in records]
        stmt = sqlite_insert(table)
        update_values = {c: stmt.excluded[c] for c in clean[0] if c not in conflict_cols}
        if update_values:
            stmt = stmt.on_conflict_do_update(
                index_elements=conflict_cols,
                set_=update_values,
            )
        else:
            stmt = stmt.on_conflict_do_nothing(index_elements=conflict_cols)
        conn.execute(stmt, clean)
        return len(clean)

    def _bulk_insert(self, table: Table, records: list[dict]) -> int:
        if not records:
            return 0
        clean = [self._filter_cols(table, r) for r in records]
        with self.engine.begin() as conn:
            conn.execute(table.insert(), clean)
        return len(clean)

    @staticmethod
    def _filter_cols(table: Table, record: dict) -> dict:
        """Drop keys that don't have a corresponding column."""
        valid = {c.name for c in table.columns}
        return {k: v for k, v in record.items() if k in valid}
