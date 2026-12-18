from __future__ import annotations

import hashlib
import shutil
import sqlite3
import stat
import tomllib
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, event, text
from sqlalchemy.exc import IntegrityError

from db.database import Database
from db.migrations import HEAD_REVISION, migrate_database
from features.pipeline import FeaturePipeline
from models.predict import get_predictions
from scheduler import JobExecutionError, job_squad_stats

# Live rows require created_at (wall clock) strictly before kickoff, so fixture kickoffs are
# anchored to today instead of a calendar date that eventually slips into the past.
FUTURE_KICKOFF = pd.Timestamp.now(tz="UTC").floor("D") + pd.Timedelta(days=60, hours=15)

ROOT = Path(__file__).resolve().parents[1]


def _url(path: Path) -> str:
    return f"sqlite:///{path}"


class _GoalModel:
    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.ones(len(frame))


class _OutcomeModel:
    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return np.tile(np.array([0.2, 0.3, 0.5]), (len(frame), 1))


class _Bundle:
    feature_names = ["rating"]
    outcome_feature_names = [
        "rating",
        "predicted_home_goals",
        "predicted_away_goals",
        "predicted_goal_diff",
    ]
    home_goal_model = _GoalModel()
    away_goal_model = _GoalModel()
    outcome_model = _OutcomeModel()
    metadata = {
        "model_name": "test-model",
        "model_version": "1.0",
        "training_cutoff": "2026-01-01T00:00:00+00:00",
        "schema_version": "3",
        "build_id": "a" * 64,
        "probability_ensemble": {
            "strategy": "fixed-linear-blend",
            "classifier_weight": 1.0,
            "poisson_weight": 0.0,
            "poisson_max_goals": 10,
        },
    }

    def validate_base_features(self, frame: pd.DataFrame) -> None:
        assert list(frame.columns) == self.feature_names


class _Pipeline:
    cutoff = "2026-07-01T15:00:00Z"

    def build_fixtures_predict_set(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "match_id": 501,
                    "source": "fixture",
                    "home_team_name": "Home",
                    "away_team_name": "Away",
                    "utc_date": FUTURE_KICKOFF,
                    "feature_data_cutoff": pd.Timestamp(self.cutoff),
                    "league_key": "premier_league",
                    "rating": 1.0,
                }
            ]
        )


def test_snapshot_replays_are_idempotent(tmp_path: Path) -> None:
    url = _url(tmp_path / "snapshots.db")
    migrate_database(url)
    db = Database(url)
    common = {
        "source": "fixture",
        "league_key": "premier_league",
        "season": 2026,
        "team_name": "A",
        "scraped_at": "2026-07-30T12:00:00+00:00",
    }
    possession = {**common, "possession_pct": 55.0}
    defense = {**common, "tackles": 10}
    injury = {
        "source": "fixture",
        "team_name": "A",
        "player_name": "Player One",
        "status": "injured",
        "scraped_at": "2026-07-30T12:00:00+00:00",
    }

    db.insert_possession_stats([possession])
    db.insert_possession_stats([{**possession, "possession_pct": 56.0}])
    db.insert_defensive_stats([defense])
    db.insert_defensive_stats([{**defense, "tackles": 11}])
    db.insert_injuries([injury])
    db.insert_injuries([{**injury, "reason": "updated"}])

    with db.engine.connect() as connection:
        counts = {
            table: connection.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar_one()
            for table in ("possession_stats", "defensive_stats", "injury_reports")
        }
    assert counts == {"possession_stats": 1, "defensive_stats": 1, "injury_reports": 1}


@pytest.mark.parametrize(
    ("method_name", "record", "missing_field"),
    [
        (
            "insert_xg_stats",
            {
                "source": "fixture",
                "league_key": "league",
                "season": 2026,
                "team_name": "A",
                "scraped_at": "cutoff",
            },
            "league_key",
        ),
        (
            "insert_possession_stats",
            {
                "source": "fixture",
                "league_key": "league",
                "season": 2026,
                "team_name": "A",
                "scraped_at": "cutoff",
            },
            "season",
        ),
        (
            "insert_defensive_stats",
            {
                "source": "fixture",
                "league_key": "league",
                "season": 2026,
                "team_name": "A",
                "scraped_at": "cutoff",
            },
            "team_name",
        ),
        (
            "insert_injuries",
            {
                "source": "fixture",
                "team_name": "A",
                "player_name": "P",
                "status": "injured",
                "scraped_at": "cutoff",
            },
            "player_name",
        ),
        (
            "insert_odds",
            {
                "source": "fixture",
                "league_key": "league",
                "home_team": "A",
                "away_team": "B",
                "match_date": "kickoff",
                "scraped_at": "cutoff",
            },
            "scraped_at",
        ),
    ],
)
def test_snapshot_writes_reject_incomplete_identity(
    tmp_path: Path, method_name: str, record: dict, missing_field: str
) -> None:
    url = _url(tmp_path / f"{method_name}.db")
    migrate_database(url)
    database = Database(url)
    invalid = {**record, missing_field: "   " if missing_field != "season" else None}

    with pytest.raises(ValueError, match="identity"):
        getattr(database, method_name)([invalid])


def test_snapshot_unique_identity_is_safe_across_database_instances(tmp_path: Path) -> None:
    url = _url(tmp_path / "concurrent-snapshots.db")
    migrate_database(url)
    record = {
        "source": "fixture",
        "league_key": "league",
        "season": 2026,
        "team_name": "A",
        "scraped_at": "cutoff",
        "possession_pct": 55.0,
    }

    def replay(_index: int) -> int:
        return Database(url).insert_possession_stats([record])

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(replay, range(8)))

    with Database(url).engine.connect() as connection:
        assert connection.execute(text("SELECT COUNT(*) FROM possession_stats")).scalar_one() == 1


def test_snapshot_schema_rejects_null_identity_bypassing_application(tmp_path: Path) -> None:
    url = _url(tmp_path / "direct-null-snapshot.db")
    migrate_database(url)
    database = Database(url)

    with pytest.raises(IntegrityError):
        with database.engine.begin() as connection:
            connection.execute(
                text(
                    """
                    INSERT INTO possession_stats
                        (source, league_key, season, team_name, scraped_at)
                    VALUES ('fixture', NULL, 2026, 'A', 'cutoff')
                    """
                )
            )


def test_squad_stats_job_is_atomic_on_mid_snapshot_failure(tmp_path: Path) -> None:
    url = _url(tmp_path / "atomic-squad.db")
    migrate_database(url)
    database = Database(url)

    class InvalidSecondWriteScraper:
        def scrape_all_stats(self, league_key: str, season: int) -> dict[str, list[dict]]:
            common = {
                "source": "fixture",
                "league_key": league_key,
                "season": season,
                "team_name": "A",
                "scraped_at": "2026-07-30T12:00:00+00:00",
            }
            return {
                "xg": [{**common, "xg": 1.2}],
                "possession": [{**common, "possession_pct": object()}],
                "defense": [{**common, "tackles": 10}],
            }

    with pytest.raises(JobExecutionError):
        job_squad_stats(
            database,
            InvalidSecondWriteScraper(),
            leagues={"premier_league": "PL"},
            season=2026,
        )

    with database.engine.connect() as connection:
        assert [
            connection.exec_driver_sql(f"SELECT COUNT(*) FROM {table}").scalar_one()
            for table in ("xg_stats", "possession_stats", "defensive_stats")
        ] == [0, 0, 0]


def test_head_stamped_schema_missing_named_index_is_rejected(tmp_path: Path) -> None:
    database_path = tmp_path / "missing-index.db"
    migrate_database(_url(database_path))
    with closing(sqlite3.connect(database_path)) as connection, connection:
        connection.execute("DROP INDEX ix_odds_teams_date")

    with pytest.raises(RuntimeError, match="odds missing indexes.*ix_odds_teams_date"):
        migrate_database(_url(database_path))


def test_direct_sql_rejects_post_kickoff_live_prediction(tmp_path: Path) -> None:
    url = _url(tmp_path / "direct-sql.db")
    migrate_database(url)
    db = Database(url)

    with pytest.raises(IntegrityError):
        with db.engine.begin() as connection:
            connection.execute(
                text(
                    """
                    INSERT INTO predictions_log (
                        match_id, match_date, model_name, model_version, run_kind, run_id,
                        artifact_id, feature_data_cutoff, created_at
                    ) VALUES (
                        999, '2026-08-15T15:00:00+00:00', 'model', '1', 'live', 'run',
                        'artifact', '2026-08-01T00:00:00+00:00',
                        '2026-08-15T15:00:01+00:00'
                    )
                    """
                )
            )


def test_canonicalization_rejects_naive_kickoff() -> None:
    frame = pd.DataFrame(
        [
            {
                "source": "fixture",
                "match_id": 1,
                "utc_date": "2026-01-01T12:00:00",
                "home_team_name": "A",
                "away_team_name": "B",
                "status": "SCHEDULED",
            }
        ]
    )

    with pytest.raises(ValueError, match="explicit timezone"):
        FeaturePipeline.canonicalize_matches(frame)


def test_prediction_persists_cutoff_and_rejects_retry_drift(tmp_path: Path) -> None:
    url = _url(tmp_path / "feature-cutoff.db")
    migrate_database(url)
    database = Database(url)
    first = get_predictions(database=database, bundle=_Bundle(), pipeline=_Pipeline())
    assert first[0]["feature_data_cutoff"] == "2026-07-01T15:00:00+00:00"

    class DriftedPipeline(_Pipeline):
        cutoff = "2026-07-02T15:00:00Z"

    with pytest.raises(ValueError, match="feature_data_cutoff.*existing prediction"):
        get_predictions(database=database, bundle=_Bundle(), pipeline=DriftedPipeline())


def test_migration_deduplicates_legacy_snapshot_rows(tmp_path: Path) -> None:
    database_path = tmp_path / "legacy-snapshots.db"
    with closing(sqlite3.connect(database_path)) as connection, connection:
        connection.execute(
            "CREATE TABLE possession_stats (id INTEGER PRIMARY KEY, source VARCHAR(50), "
            "league_key VARCHAR(50), season INTEGER, team_name VARCHAR(100), "
            "possession_pct FLOAT, progressive_passes INTEGER, progressive_carries INTEGER, "
            "touches_att_third INTEGER, carries_into_box INTEGER, scraped_at VARCHAR(30))"
        )
        connection.executemany(
            "INSERT INTO possession_stats "
            "(id, source, league_key, season, team_name, possession_pct, scraped_at) "
            "VALUES (?, 'fixture', 'league', 2026, 'A', ?, 'cutoff')",
            [(1, 55.0), (2, 56.0)],
        )

    migrate_database(_url(database_path))

    with closing(sqlite3.connect(database_path)) as connection, connection:
        assert connection.execute(
            "SELECT COUNT(*), possession_pct FROM possession_stats"
        ).fetchone() == (1, 56.0)


def test_migration_deduplicates_provider_identity_before_normalizing_sources(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "legacy-provider-collision.db"
    url = _url(database_path)
    config = Config()
    config.attributes["configure_logger"] = False
    config.set_main_option("script_location", str(ROOT / "migrations"))
    config.set_main_option("sqlalchemy.url", url)
    command.upgrade(config, "0003_persistence_invariants")
    with closing(sqlite3.connect(database_path)) as connection, connection:
        connection.executemany(
            "INSERT INTO matches (id, match_id, source, home_team_name) VALUES (?, 77, ?, ?)",
            [(1, None, "older"), (2, "   ", "newer")],
        )

    migrate_database(url)

    with closing(sqlite3.connect(database_path)) as connection, connection:
        rows = connection.execute(
            "SELECT id, match_id, source, home_team_name FROM matches"
        ).fetchall()
    assert rows == [(2, 77, "legacy-unknown", "newer")]


@pytest.mark.parametrize(
    "failure_prefix",
    [
        "CREATE TABLE MATCH_DETAILS",
        "INSERT OR IGNORE INTO MATCH_DETAILS",
        "DROP TABLE MATCH_DETAILS_0004",
    ],
)
def test_interrupted_match_detail_source_migration_replays_without_data_loss(
    tmp_path: Path, failure_prefix: str
) -> None:
    database_path = tmp_path / f"interrupted-0005-{failure_prefix.split()[0].lower()}.db"
    url = _url(database_path)
    config = Config()
    config.attributes["configure_logger"] = False
    config.set_main_option("script_location", str(ROOT / "migrations"))
    config.set_main_option("sqlalchemy.url", url)
    command.upgrade(config, "0004_backend_safety")
    with closing(sqlite3.connect(database_path)) as connection, connection:
        connection.execute(
            "INSERT INTO matches (match_id, source, status) VALUES (77, 'football-data.org', 'FINISHED')"
        )
        connection.execute(
            "INSERT INTO match_details (match_id, goals) VALUES (77, '[{\"minute\": 9}]')"
        )

    injected = False

    def fail_at_checkpoint(
        _connection, _cursor, statement: str, _parameters, _context, _executemany
    ) -> None:
        nonlocal injected
        normalized = " ".join(statement.upper().split())
        if not injected and normalized.startswith(failure_prefix):
            injected = True
            raise RuntimeError("injected 0005 interruption")

    event.listen(Engine, "before_cursor_execute", fail_at_checkpoint)
    try:
        with pytest.raises(RuntimeError, match="injected 0005 interruption"):
            migrate_database(url)
    finally:
        event.remove(Engine, "before_cursor_execute", fail_at_checkpoint)

    assert injected
    assert migrate_database(url) == HEAD_REVISION
    with closing(sqlite3.connect(database_path)) as connection:
        revision = connection.execute("SELECT version_num FROM alembic_version").fetchone()[0]
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        rows = connection.execute(
            "SELECT id, source, match_id, goals FROM match_details"
        ).fetchall()
    assert revision == HEAD_REVISION
    assert "match_details_0004" not in tables
    assert rows == [(1, "football-data.org", 77, '[{"minute": 9}]')]


def test_interrupted_backend_safety_migration_rolls_back_and_replays_deterministically(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "interrupted-backend-safety.db"
    url = _url(database_path)
    config = Config()
    config.attributes["configure_logger"] = False
    config.set_main_option("script_location", str(ROOT / "migrations"))
    config.set_main_option("sqlalchemy.url", url)
    command.upgrade(config, "0003_persistence_invariants")
    with closing(sqlite3.connect(database_path)) as connection, connection:
        connection.executemany(
            "INSERT INTO matches (id, match_id, source, home_team_name) VALUES (?, 77, ?, ?)",
            [(1, None, "older"), (2, "   ", "newer")],
        )
        connection.execute(
            """
            INSERT INTO predictions_log (
                id, match_id, match_date, model_name, model_version, run_kind, run_id,
                artifact_id, feature_data_cutoff, created_at
            ) VALUES (
                10, 77, '2026-08-15T15:00:00+00:00', 'model', '1', 'live', 'run',
                'artifact', '2026-08-01T00:00:00+00:00', '2026-08-02T00:00:00+00:00'
            )
            """
        )

    saw_normalizing_delete = False
    injected_failure = False

    def fail_after_deduplication_started(
        _connection, _cursor, statement: str, _parameters, _context, _executemany
    ) -> None:
        nonlocal saw_normalizing_delete, injected_failure
        normalized = " ".join(statement.upper().split())
        if normalized.startswith("DELETE FROM MATCHES WHERE ID NOT IN"):
            saw_normalizing_delete = True
        if saw_normalizing_delete and normalized.startswith("UPDATE MATCHES SET SOURCE"):
            injected_failure = True
            raise RuntimeError("injected migration interruption")

    event.listen(Engine, "before_cursor_execute", fail_after_deduplication_started)
    try:
        with pytest.raises(RuntimeError, match="injected migration interruption"):
            migrate_database(url)
    finally:
        event.remove(Engine, "before_cursor_execute", fail_after_deduplication_started)

    assert saw_normalizing_delete and injected_failure
    backup_path = tmp_path / f"interrupted-backend-safety.db.pre-{HEAD_REVISION}.bak"
    backup_digest = hashlib.sha256(backup_path.read_bytes()).hexdigest()
    assert stat.S_IMODE(backup_path.stat().st_mode) == 0o600

    def read_pre_migration_state(path: Path) -> tuple[str, list[tuple], list[tuple]]:
        with closing(sqlite3.connect(path)) as connection:
            revision = connection.execute("SELECT version_num FROM alembic_version").fetchone()[0]
            matches = connection.execute(
                "SELECT id, match_id, source, home_team_name FROM matches ORDER BY id"
            ).fetchall()
            predictions = connection.execute(
                "SELECT id, run_kind, artifact_id FROM predictions_log ORDER BY id"
            ).fetchall()
        return revision, matches, predictions

    expected_pre_migration_state = (
        "0003_persistence_invariants",
        [(1, 77, None, "older"), (2, 77, "   ", "newer")],
        [(10, "live", "artifact")],
    )
    assert read_pre_migration_state(database_path) == expected_pre_migration_state
    assert read_pre_migration_state(backup_path) == expected_pre_migration_state

    restored_path = tmp_path / "restored-from-backup.db"
    shutil.copyfile(backup_path, restored_path)
    assert migrate_database(url) == HEAD_REVISION
    assert migrate_database(_url(restored_path)) == HEAD_REVISION

    def read_final_state(path: Path) -> tuple[list[tuple], list[tuple]]:
        with closing(sqlite3.connect(path)) as connection:
            matches = connection.execute(
                "SELECT id, match_id, source, home_team_name FROM matches ORDER BY id"
            ).fetchall()
            predictions = connection.execute(
                "SELECT id, source, run_kind, artifact_id FROM predictions_log ORDER BY id"
            ).fetchall()
        return matches, predictions

    expected_final_state = (
        [(2, 77, "legacy-unknown", "newer")],
        [(10, "legacy-unknown", "legacy", "artifact-safety-excluded-10")],
    )
    assert read_final_state(database_path) == expected_final_state
    assert read_final_state(restored_path) == expected_final_state
    assert hashlib.sha256(backup_path.read_bytes()).hexdigest() == backup_digest
    assert stat.S_IMODE(backup_path.stat().st_mode) == 0o600


def test_migration_preserves_unverifiable_live_rows_as_explicit_legacy(tmp_path: Path) -> None:
    database_path = tmp_path / "prior-head.db"
    url = _url(database_path)
    config = Config()
    config.attributes["configure_logger"] = False
    config.set_main_option("script_location", str(ROOT / "migrations"))
    config.set_main_option("sqlalchemy.url", url)
    command.upgrade(config, "0002_artifact_identity")
    with closing(sqlite3.connect(database_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO predictions_log (
                match_id, match_date, model_name, model_version, run_kind, run_id,
                artifact_id, created_at
            ) VALUES (1, '2026-08-15T15:00:00+00:00', 'model', '1', 'live', 'run',
                      'artifact', '2026-08-01T00:00:00+00:00')
            """
        )

    migrate_database(url)

    with closing(sqlite3.connect(database_path)) as connection, connection:
        row = connection.execute(
            "SELECT run_kind, artifact_id, feature_data_cutoff FROM predictions_log"
        ).fetchone()
    assert row == ("legacy", "artifact:unverified-cutoff-1", None)


def test_documentation_and_dependencies_match_current_contract() -> None:
    readme = (ROOT / "README.md").read_text()
    with (ROOT / "pyproject.toml").open("rb") as pyproject_file:
        config = tomllib.load(pyproject_file)

    assert "binds source, competition and season coverage into bundle metadata" in readme
    assert "Coverage metadata unavailable" in readme
    assert (
        "Current model bundles do not record provider, competition or season coverage."
        not in readme
    )
    assert not any(
        dependency.startswith("lxml") for dependency in config["project"]["dependencies"]
    )
    assert config["build-system"]["requires"] == ["setuptools==84.2.1"]
    assert "setuptools==84.2.1" in config["project"]["optional-dependencies"]["dev"]
