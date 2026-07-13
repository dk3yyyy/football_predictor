from __future__ import annotations

import json
import socket
import sqlite3
import stat
from contextlib import closing
from pathlib import Path

import pytest
from sqlalchemy import Column, Integer, Table, inspect, text

from config import settings
from db import demo_data
from db.database import Database
from db.database import metadata as application_metadata
from db.demo_data import bootstrap_demo_data
from db.migrations import HEAD_REVISION, migrate_database


def _url(path: Path) -> str:
    return f"sqlite:///{path}"


def _prediction(**overrides: object) -> dict:
    record = {
        "match_id": 101,
        "source": "fixture",
        "home_team": "Northbridge FC",
        "away_team": "Riverside Athletic",
        "match_date": "2026-08-15T15:00:00+00:00",
        "league_key": "demo_league",
        "model_name": "temporal-stacked-xgboost",
        "model_version": "3.0.0",
        "run_kind": "live",
        "run_id": "live-2026-08-15",
        "artifact_id": "artifact-default",
        "feature_data_cutoff": "2026-08-01T00:00:00+00:00",
        "pred_home_win": 0.5,
        "pred_draw": 0.3,
        "pred_away_win": 0.2,
        "confidence": 0.5,
        "created_at": "2026-08-02T00:00:00+00:00",
    }
    record.update(overrides)
    return record


def _rewrite_prediction_schema(database_path: Path, old: str, new: str) -> None:
    with closing(sqlite3.connect(database_path)) as connection, connection:
        schema = connection.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='predictions_log'"
        ).fetchone()[0]
        assert old in schema
        connection.execute("PRAGMA writable_schema = ON")
        connection.execute(
            "UPDATE sqlite_master SET sql = ? WHERE type='table' AND name='predictions_log'",
            (schema.replace(old, new),),
        )
        connection.execute("PRAGMA writable_schema = OFF")
        schema_version = connection.execute("PRAGMA schema_version").fetchone()[0]
        connection.execute(f"PRAGMA schema_version = {schema_version + 1}")


def test_database_construction_does_not_mutate_schema(tmp_path: Path) -> None:
    db = Database(_url(tmp_path / "empty.db"))

    assert inspect(db.engine).get_table_names() == []


def test_migration_is_idempotent_on_empty_database(tmp_path: Path) -> None:
    url = _url(tmp_path / "current.db")

    assert migrate_database(url) == HEAD_REVISION
    assert migrate_database(url) == HEAD_REVISION

    db = Database(url)
    columns = {column["name"] for column in inspect(db.engine).get_columns("predictions_log")}
    assert {"run_kind", "run_id"} <= columns
    with db.engine.connect() as connection:
        revision = connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
    assert revision == HEAD_REVISION


def test_migration_rejects_a_head_stamped_incomplete_schema(tmp_path: Path) -> None:
    database_path = tmp_path / "false-head.db"
    with closing(sqlite3.connect(database_path)) as connection, connection:
        connection.execute("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)")
        connection.execute("INSERT INTO alembic_version (version_num) VALUES (?)", (HEAD_REVISION,))

    with pytest.raises(RuntimeError, match="schema compatibility validation failed"):
        migrate_database(_url(database_path))


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (
            "UNIQUE (source, match_id, model_name, model_version, run_kind, artifact_id)",
            "UNIQUE (match_id)",
        ),
        (
            "actual_winner IN ('HOME_TEAM', 'DRAW', 'AWAY_TEAM')",
            "actual_winner IN ('HOME_TEAM', 'DRAW', 'AWAY_TEAM', 'CANCELLED')",
        ),
        ("artifact_id VARCHAR(100) NOT NULL", "artifact_id VARCHAR(100)"),
    ],
)
def test_migration_rejects_same_name_schema_definition_drift(
    tmp_path: Path, old: str, new: str
) -> None:
    database_path = tmp_path / "same-name-drift.db"
    migrate_database(_url(database_path))
    _rewrite_prediction_schema(database_path, old, new)

    with pytest.raises(RuntimeError, match="schema compatibility validation failed"):
        migrate_database(_url(database_path))


def test_initial_revision_does_not_create_tables_from_current_application_metadata(
    tmp_path: Path,
) -> None:
    probe = Table("future_probe", application_metadata, Column("id", Integer, primary_key=True))
    url = _url(tmp_path / "frozen-revision.db")

    try:
        migrate_database(url)
        assert "future_probe" not in inspect(Database(url).engine).get_table_names()
    finally:
        application_metadata.remove(probe)


def test_legacy_database_backup_is_owner_only(tmp_path: Path) -> None:
    database_path = tmp_path / "private.db"
    with closing(sqlite3.connect(database_path)) as connection, connection:
        connection.execute("CREATE TABLE legacy_data (id INTEGER PRIMARY KEY)")
    database_path.chmod(0o644)

    migrate_database(_url(database_path))

    backup_path = tmp_path / f"private.db.pre-{HEAD_REVISION}.bak"
    assert stat.S_IMODE(backup_path.stat().st_mode) == 0o600


def test_legacy_database_backup_includes_committed_wal_rows(tmp_path: Path) -> None:
    database_path = tmp_path / "wal.db"
    with closing(sqlite3.connect(database_path)) as writer, writer:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        writer.execute("CREATE TABLE legacy_data (id INTEGER PRIMARY KEY, value TEXT)")
        writer.commit()
        writer.execute("INSERT INTO legacy_data (value) VALUES ('committed-in-wal')")
        writer.commit()

        migrate_database(_url(database_path))

        backup_path = tmp_path / f"wal.db.pre-{HEAD_REVISION}.bak"
        with closing(sqlite3.connect(backup_path)) as backup, backup:
            assert backup.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            assert (
                backup.execute("SELECT value FROM legacy_data").fetchone()[0] == "committed-in-wal"
            )


def test_legacy_migration_deduplicates_without_claiming_live_provenance(tmp_path: Path) -> None:
    url = _url(tmp_path / "legacy.db")
    db = Database(url)
    with db.engine.begin() as connection:
        connection.execute(
            text(
                """
                CREATE TABLE predictions_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    match_id INTEGER,
                    model_name VARCHAR(50),
                    model_version VARCHAR(20),
                    pred_home_win FLOAT,
                    pred_draw FLOAT,
                    pred_away_win FLOAT,
                    actual_winner VARCHAR(20),
                    correct BOOLEAN,
                    created_at VARCHAR(30)
                )
                """
            )
        )
        connection.execute(
            text(
                """
                INSERT INTO predictions_log
                    (match_id, model_name, model_version, pred_home_win, pred_draw,
                     pred_away_win, actual_winner, correct, created_at)
                VALUES
                    (7, 'model', '1', 0.1, 0.2, 0.7, 'AWAY_TEAM', 1, '2024-01-01'),
                    (7, 'model', '1', 0.7, 0.2, 0.1, NULL, NULL, '2024-01-02')
                """
            )
        )

    migrate_database(url)

    assert (tmp_path / f"legacy.db.pre-{HEAD_REVISION}.bak").is_file()
    with db.engine.connect() as connection:
        rows = (
            connection.execute(
                text(
                    "SELECT id, run_kind, pred_home_win, actual_winner, correct "
                    "FROM predictions_log WHERE match_id = 7"
                )
            )
            .mappings()
            .all()
        )
    assert [dict(row) for row in rows] == [
        {
            "id": 2,
            "run_kind": "legacy",
            "pred_home_win": 0.7,
            "actual_winner": "AWAY_TEAM",
            "correct": False,
        }
    ]


def test_legacy_migration_recomputes_partial_conflicting_evaluation(tmp_path: Path) -> None:
    url = _url(tmp_path / "legacy-conflict.db")
    db = Database(url)
    with db.engine.begin() as connection:
        connection.execute(
            text(
                """
                CREATE TABLE predictions_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    match_id INTEGER,
                    model_name VARCHAR(50),
                    model_version VARCHAR(20),
                    pred_home_win FLOAT,
                    pred_draw FLOAT,
                    pred_away_win FLOAT,
                    actual_winner VARCHAR(20),
                    correct BOOLEAN,
                    created_at VARCHAR(30)
                )
                """
            )
        )
        connection.execute(
            text(
                """
                INSERT INTO predictions_log
                    (match_id, model_name, model_version, pred_home_win, pred_draw,
                     pred_away_win, actual_winner, correct, created_at)
                VALUES
                    (8, 'model', '1', 0.1, 0.2, 0.7, 'AWAY_TEAM', 1, '2024-01-01'),
                    (8, 'model', '1', 0.1, 0.8, 0.1, 'DRAW', NULL, '2024-01-02')
                """
            )
        )

    migrate_database(url)

    with db.engine.connect() as connection:
        row = connection.execute(
            text(
                "SELECT id, pred_home_win, pred_draw, pred_away_win, actual_winner, correct "
                "FROM predictions_log WHERE match_id = 8"
            )
        ).one()
    assert tuple(row) == (2, 0.1, 0.8, 0.1, "DRAW", True)


def test_legacy_migration_does_not_invent_correctness_without_complete_probabilities(
    tmp_path: Path,
) -> None:
    url = _url(tmp_path / "legacy-incomplete-probabilities.db")
    db = Database(url)
    with db.engine.begin() as connection:
        connection.execute(
            text(
                """
                CREATE TABLE predictions_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    match_id INTEGER,
                    model_name VARCHAR(50),
                    model_version VARCHAR(20),
                    pred_home_win FLOAT,
                    pred_draw FLOAT,
                    pred_away_win FLOAT,
                    actual_winner VARCHAR(20),
                    correct BOOLEAN,
                    created_at VARCHAR(30)
                )
                """
            )
        )
        connection.execute(
            text(
                """
                INSERT INTO predictions_log
                    (match_id, model_name, model_version, pred_home_win, pred_draw,
                     pred_away_win, actual_winner, correct, created_at)
                VALUES
                    (9, 'model', '1', 0.7, NULL, 0.3, 'HOME_TEAM', 1, '2024-01-01')
                """
            )
        )

    migrate_database(url)

    with db.engine.connect() as connection:
        row = connection.execute(
            text("SELECT actual_winner, correct FROM predictions_log WHERE match_id = 9")
        ).one()
    assert tuple(row) == ("HOME_TEAM", None)


def test_prediction_upsert_is_idempotent_and_separates_run_kinds(tmp_path: Path) -> None:
    url = _url(tmp_path / "predictions.db")
    migrate_database(url)
    db = Database(url)

    first_id = db.log_prediction(_prediction(pred_home_win=0.5, created_at="2026-08-01T00:00:00Z"))
    second_id = db.log_prediction(
        _prediction(
            pred_home_win=0.6,
            pred_away_win=0.1,
            run_id="rerun",
            created_at="2026-08-02T00:00:00Z",
        )
    )
    backtest_id = db.log_prediction(
        _prediction(
            run_kind="backtest",
            run_id="holdout-v1",
            created_at="2026-08-03T00:00:00Z",
        )
    )

    assert first_id == second_id
    assert backtest_id != first_id
    with db.engine.connect() as connection:
        rows = (
            connection.execute(
                text(
                    "SELECT run_kind, run_id, pred_home_win, created_at "
                    "FROM predictions_log ORDER BY run_kind"
                )
            )
            .mappings()
            .all()
        )
    assert [dict(row) for row in rows] == [
        {
            "run_kind": "backtest",
            "run_id": "holdout-v1",
            "pred_home_win": 0.5,
            "created_at": "2026-08-03T00:00:00Z",
        },
        {
            "run_kind": "live",
            "run_id": "live-2026-08-15",
            "pred_home_win": 0.5,
            "created_at": "2026-08-01T00:00:00Z",
        },
    ]


def test_prediction_identity_preserves_distinct_artifacts_and_retries_in_place(
    tmp_path: Path,
) -> None:
    url = _url(tmp_path / "artifact-identity.db")
    migrate_database(url)
    db = Database(url)

    artifact_a = db.log_prediction(
        _prediction(artifact_id="artifact-a", run_id="artifact-a:attempt-1")
    )
    artifact_a_retry = db.log_prediction(
        _prediction(
            artifact_id="artifact-a",
            run_id="artifact-a:attempt-2",
            pred_home_win=0.6,
            pred_away_win=0.1,
        )
    )
    artifact_b = db.log_prediction(
        _prediction(artifact_id="artifact-b", run_id="artifact-b:attempt-1")
    )

    assert artifact_a_retry == artifact_a
    assert artifact_b != artifact_a
    with db.engine.connect() as connection:
        rows = connection.execute(
            text(
                "SELECT artifact_id, run_id, pred_home_win FROM predictions_log "
                "ORDER BY artifact_id"
            )
        ).all()
    assert [tuple(row) for row in rows] == [
        ("artifact-a", "artifact-a:attempt-1", 0.5),
        ("artifact-b", "artifact-b:attempt-1", 0.5),
    ]
    db.update_predictions_for_match("fixture", 101, "HOME_TEAM")
    assert db.get_prediction_accuracy("temporal-stacked-xgboost", "3.0.0", "artifact-a") == {
        "total": 1,
        "correct": 1,
        "accuracy_pct": 100.0,
    }


def test_match_replay_requires_normalized_provider_identity(tmp_path: Path) -> None:
    url = _url(tmp_path / "match-identity.db")
    migrate_database(url)
    db = Database(url)

    for source in (None, "", "   "):
        with pytest.raises(ValueError, match="source"):
            db.upsert_matches([{"match_id": 42, "source": source}])

    db.upsert_matches([{"match_id": 42, "source": " fixture ", "status": "SCHEDULED"}])
    db.upsert_matches([{"match_id": 42, "source": "fixture", "status": "FINISHED"}])
    with db.engine.connect() as connection:
        rows = connection.execute(text("SELECT source, status FROM matches")).all()
    assert [tuple(row) for row in rows] == [("fixture", "FINISHED")]


def test_prediction_results_are_scoped_by_provider_identity(tmp_path: Path) -> None:
    url = _url(tmp_path / "provider-results.db")
    migrate_database(url)
    db = Database(url)
    fixture_id = db.log_prediction(_prediction(source="fixture", artifact_id="artifact-a"))
    other_id = db.log_prediction(_prediction(source="other", artifact_id="artifact-a"))

    db.update_predictions_for_match("fixture", 101, "HOME_TEAM")

    with db.engine.connect() as connection:
        rows = connection.execute(
            text("SELECT id, actual_winner FROM predictions_log ORDER BY id")
        ).all()
    assert [tuple(row) for row in rows] == [(fixture_id, "HOME_TEAM"), (other_id, None)]


@pytest.mark.parametrize(
    "probabilities",
    [
        (2.0, -1.0, 0.0),
        (0.5, 0.3, 0.3),
        (float("nan"), 0.5, 0.5),
        (None, 0.5, 0.5),
    ],
)
def test_prediction_storage_rejects_invalid_probability_vectors(
    tmp_path: Path, probabilities: tuple[object, object, object]
) -> None:
    url = _url(tmp_path / "invalid-probabilities.db")
    migrate_database(url)
    db = Database(url)

    with pytest.raises(ValueError, match="probabilit"):
        db.log_prediction(
            _prediction(
                pred_home_win=probabilities[0],
                pred_draw=probabilities[1],
                pred_away_win=probabilities[2],
            )
        )


def test_live_prediction_requires_cutoff_no_later_than_creation(tmp_path: Path) -> None:
    url = _url(tmp_path / "cutoff-chronology.db")
    migrate_database(url)
    db = Database(url)

    with pytest.raises(ValueError, match="cutoff.*created_at"):
        db.log_prediction(
            _prediction(
                feature_data_cutoff="2026-08-02T00:00:00+00:00",
                created_at="2026-08-01T00:00:00+00:00",
            )
        )


def test_tied_prediction_abstains_from_correctness_and_metrics(tmp_path: Path) -> None:
    url = _url(tmp_path / "tie-policy.db")
    migrate_database(url)
    db = Database(url)
    prediction_id = db.log_prediction(
        _prediction(
            pred_home_win=0.4,
            pred_draw=0.4,
            pred_away_win=0.2,
            actual_winner="HOME_TEAM",
        )
    )

    with db.engine.connect() as connection:
        assert (
            connection.execute(
                text("SELECT correct FROM predictions_log WHERE id=:id"), {"id": prediction_id}
            ).scalar_one_or_none()
            is None
        )
    assert (
        db.get_prediction_accuracy("temporal-stacked-xgboost", "3.0.0", "artifact-default")["total"]
        == 0
    )


def test_prediction_storage_rejects_omitted_artifact_without_mutating_rows(
    tmp_path: Path,
) -> None:
    url = _url(tmp_path / "missing-artifact.db")
    migrate_database(url)
    db = Database(url)
    original_id = db.log_prediction(_prediction(artifact_id="artifact-a", run_id="attempt-a"))
    missing_artifact = _prediction(run_id="attempt-b", pred_home_win=0.9)
    missing_artifact.pop("artifact_id")

    with pytest.raises(ValueError, match="artifact_id"):
        db.log_prediction(missing_artifact)

    with db.engine.connect() as connection:
        rows = connection.execute(
            text("SELECT id, artifact_id, run_id, pred_home_win FROM predictions_log")
        ).all()
    assert [tuple(row) for row in rows] == [(original_id, "artifact-a", "attempt-a", 0.5)]


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("artifact_id", "   "),
        ("artifact_id", 7),
        ("run_id", "\t"),
        ("run_id", 7),
        ("model_name", "   "),
        ("model_name", 7),
        ("model_version", "\n"),
        ("model_version", 7),
    ],
)
def test_prediction_storage_rejects_blank_or_non_string_identity_without_mutation(
    tmp_path: Path, field: str, invalid: object
) -> None:
    url = _url(tmp_path / f"invalid-{field}-{type(invalid).__name__}.db")
    migrate_database(url)
    db = Database(url)
    original_id = db.log_prediction(_prediction(artifact_id="artifact-a", run_id="attempt-a"))
    invalid_prediction = _prediction(run_id="attempt-b", pred_home_win=0.9)
    invalid_prediction[field] = invalid

    with pytest.raises(ValueError, match=field):
        db.log_prediction(invalid_prediction)

    with db.engine.connect() as connection:
        rows = connection.execute(
            text("SELECT id, artifact_id, run_id, pred_home_win FROM predictions_log")
        ).all()
    assert [tuple(row) for row in rows] == [(original_id, "artifact-a", "attempt-a", 0.5)]


def test_prediction_rerun_preserves_first_unevaluated_forecast_payload(tmp_path: Path) -> None:
    url = _url(tmp_path / "immutable-unevaluated.db")
    migrate_database(url)
    db = Database(url)
    first = _prediction(
        run_id="attempt-a",
        created_at="2026-08-01T00:00:00Z",
        features_json={"x": 1},
    )
    prediction_id = db.log_prediction(first)

    retry_id = db.log_prediction(
        _prediction(
            run_id="attempt-b",
            pred_home_win=0.2,
            pred_draw=0.3,
            pred_away_win=0.5,
            created_at="2026-08-03T00:00:00Z",
            features_json={"x": 2},
        )
    )

    assert retry_id == prediction_id
    with db.engine.connect() as connection:
        row = connection.execute(
            text(
                "SELECT run_id, pred_home_win, pred_draw, pred_away_win, created_at, features_json "
                "FROM predictions_log WHERE id = :id"
            ),
            {"id": prediction_id},
        ).one()
    assert tuple(row) == (
        "attempt-a",
        0.5,
        0.3,
        0.2,
        "2026-08-01T00:00:00Z",
        '{"x": 1}',
    )


def test_match_details_keep_provider_qualified_identity(tmp_path: Path) -> None:
    url = _url(tmp_path / "provider-details.db")
    migrate_database(url)
    db = Database(url)

    db.insert_match_details({"source": "provider-a", "match_id": 7, "goals": [{"n": 1}]})
    db.insert_match_details({"source": "provider-b", "match_id": 7, "goals": [{"n": 2}]})

    with db.engine.connect() as connection:
        rows = connection.execute(
            text("SELECT source, match_id, goals FROM match_details ORDER BY source")
        ).all()
    assert [tuple(row) for row in rows] == [
        ("provider-a", 7, '[{"n": 1}]'),
        ("provider-b", 7, '[{"n": 2}]'),
    ]


def test_prediction_rerun_cannot_rewrite_an_evaluated_forecast(tmp_path: Path) -> None:
    url = _url(tmp_path / "evaluated.db")
    migrate_database(url)
    db = Database(url)
    prediction_id = db.log_prediction(
        _prediction(actual_winner="HOME_TEAM", correct=True, created_at="2026-08-01T00:00:00Z")
    )

    rerun_id = db.log_prediction(
        _prediction(
            pred_home_win=0.7,
            pred_away_win=0.0,
            actual_winner=None,
            correct=None,
            created_at="2026-08-02T00:00:00Z",
        )
    )

    assert rerun_id == prediction_id
    with db.engine.connect() as connection:
        row = connection.execute(
            text(
                "SELECT pred_home_win, run_id, actual_winner, correct, created_at "
                "FROM predictions_log WHERE id = :id"
            ),
            {"id": prediction_id},
        ).one()
    assert tuple(row) == (
        0.5,
        "live-2026-08-15",
        "HOME_TEAM",
        True,
        "2026-08-01T00:00:00Z",
    )


@pytest.mark.parametrize(
    ("created_at", "match_date"),
    [
        ("2026-08-15T15:00:00+00:00", "2026-08-15T15:00:00+00:00"),
        ("2026-08-15T15:00:01+00:00", "2026-08-15T15:00:00+00:00"),
        ("not-a-date", "2026-08-15T15:00:00+00:00"),
        ("2026-08-15T14:00:00", "2026-08-15T15:00:00+00:00"),
        ("2026-08-15T14:00:00+01:00", "2026-08-15T15:00:00+00:00"),
    ],
)
def test_live_prediction_storage_rejects_invalid_or_post_kickoff_chronology(
    tmp_path: Path, created_at: str, match_date: str
) -> None:
    url = _url(tmp_path / "invalid-live-chronology.db")
    migrate_database(url)
    db = Database(url)

    with pytest.raises(ValueError, match="live prediction.*UTC.*before kickoff"):
        db.log_prediction(_prediction(created_at=created_at, match_date=match_date))
    db.engine.dispose()


def test_prediction_storage_derives_correctness_instead_of_trusting_caller(tmp_path: Path) -> None:
    url = _url(tmp_path / "derived-correctness.db")
    migrate_database(url)
    db = Database(url)

    prediction_id = db.log_prediction(
        _prediction(
            actual_winner="HOME_TEAM",
            correct=False,
            created_at="2026-08-01T00:00:00+00:00",
        )
    )

    with db.engine.connect() as connection:
        row = connection.execute(
            text("SELECT actual_winner, correct FROM predictions_log WHERE id = :id"),
            {"id": prediction_id},
        ).one()
    assert tuple(row) == ("HOME_TEAM", True)


@pytest.mark.parametrize(
    "method_name", ["update_prediction_result", "update_predictions_for_match"]
)
def test_result_updates_reject_invalid_outcomes_without_mutating_predictions(
    tmp_path: Path, method_name: str
) -> None:
    url = _url(tmp_path / f"invalid-{method_name}.db")
    migrate_database(url)
    db = Database(url)
    prediction_id = db.log_prediction(_prediction())

    with pytest.raises(ValueError, match="actual_winner"):
        if method_name == "update_prediction_result":
            db.update_prediction_result(prediction_id, "CANCELLED")
        else:
            db.update_predictions_for_match("fixture", 101, "CANCELLED")

    with db.engine.connect() as connection:
        row = connection.execute(
            text("SELECT actual_winner, correct FROM predictions_log WHERE id = :id"),
            {"id": prediction_id},
        ).one()
    assert tuple(row) == (None, None)


def test_accuracy_fails_closed_for_historical_invalid_outcome_labels(tmp_path: Path) -> None:
    url = _url(tmp_path / "invalid-historical-outcome.db")
    migrate_database(url)
    db = Database(url)
    with db.engine.begin() as connection:
        connection.exec_driver_sql("PRAGMA ignore_check_constraints = ON")
        connection.execute(
            text(
                """
                INSERT INTO predictions_log (
                    match_id, source, match_date, model_name, model_version, run_kind, run_id,
                    artifact_id, pred_home_win, pred_draw, pred_away_win,
                    actual_winner, correct, created_at
                ) VALUES (
                    303, 'fixture', '2026-08-15T15:00:00+00:00', 'temporal-stacked-xgboost',
                    '3.0.0', 'live', 'invalid-history', 'artifact-invalid',
                    0.5, 0.3, 0.2, 'CANCELLED', 0, '2026-08-01T00:00:00+00:00'
                )
                """
            )
        )
        connection.exec_driver_sql("PRAGMA ignore_check_constraints = OFF")

    assert db.get_prediction_accuracy("temporal-stacked-xgboost", "3.0.0", "artifact-default") == {
        "total": 0,
        "correct": None,
        "accuracy_pct": None,
    }


def test_live_accuracy_excludes_historical_post_kickoff_rows(tmp_path: Path) -> None:
    url = _url(tmp_path / "historical-invalid-live.db")
    migrate_database(url)
    db = Database(url)
    db.log_prediction(
        _prediction(
            actual_winner="HOME_TEAM",
            created_at="2026-08-01T00:00:00+00:00",
        )
    )
    with db.engine.begin() as connection:
        connection.exec_driver_sql("PRAGMA ignore_check_constraints = ON")
        connection.execute(
            text(
                """
                INSERT INTO predictions_log (
                    match_id, source, match_date, model_name, model_version, run_kind, run_id, artifact_id,
                    pred_home_win, pred_draw, pred_away_win, actual_winner, correct, created_at
                ) VALUES (
                    202, 'fixture', '2026-08-15T15:00:00+00:00', 'temporal-stacked-xgboost',
                    '3.0.0', 'live', 'invalid-history', 'invalid-history', 0.5, 0.3, 0.2,
                    'HOME_TEAM', 1, '2026-08-15T15:00:00+00:00'
                )
                """
            )
        )
        connection.exec_driver_sql("PRAGMA ignore_check_constraints = OFF")

    assert db.get_prediction_accuracy("temporal-stacked-xgboost", "3.0.0", "artifact-default") == {
        "total": 1,
        "correct": 1,
        "accuracy_pct": 100.0,
    }


def test_prediction_batch_rolls_back_when_any_write_fails(tmp_path: Path) -> None:
    url = _url(tmp_path / "prediction-transaction.db")
    migrate_database(url)
    db = Database(url)

    with pytest.raises(ValueError, match="probabilit"):
        db.log_predictions(
            [
                _prediction(match_id=201),
                _prediction(match_id=202, pred_home_win=object()),
            ]
        )

    with db.engine.connect() as connection:
        assert connection.execute(text("SELECT COUNT(*) FROM predictions_log")).scalar_one() == 0


def test_live_accuracy_excludes_backtest_and_demo_rows(tmp_path: Path) -> None:
    url = _url(tmp_path / "metrics.db")
    migrate_database(url)
    db = Database(url)
    db.log_prediction(_prediction(actual_winner="HOME_TEAM", correct=True))
    db.log_prediction(
        _prediction(match_id=102, run_kind="backtest", actual_winner="HOME_TEAM", correct=False)
    )
    db.log_prediction(
        _prediction(match_id=103, run_kind="demo", actual_winner="HOME_TEAM", correct=False)
    )
    db.log_prediction(_prediction(match_id=104, actual_winner="HOME_TEAM", correct=None))
    db.log_prediction(
        _prediction(
            match_id=105,
            model_version="2.0.0",
            actual_winner="HOME_TEAM",
            correct=False,
        )
    )

    assert db.get_prediction_accuracy(
        "temporal-stacked-xgboost", "3.0.0", "artifact-default", run_kind="live"
    ) == {
        "total": 2,
        "correct": 2,
        "accuracy_pct": 100.0,
    }


def test_failed_batch_is_rolled_back(tmp_path: Path) -> None:
    url = _url(tmp_path / "transaction.db")
    migrate_database(url)
    db = Database(url)

    with pytest.raises(ValueError, match="identity"):
        db.upsert_matches(
            [
                {"match_id": 1, "source": "fixture", "home_team_name": "Valid"},
                {"match_id": None, "source": "fixture", "home_team_name": "Invalid"},
            ]
        )

    with db.engine.connect() as connection:
        assert connection.execute(text("SELECT COUNT(*) FROM matches")).scalar_one() == 0


def test_identical_odds_snapshot_replay_is_idempotent(tmp_path: Path) -> None:
    url = _url(tmp_path / "snapshots.db")
    migrate_database(url)
    db = Database(url)
    record = {
        "source": "fixture",
        "league_key": "premier_league",
        "home_team": "A",
        "away_team": "B",
        "match_date": "2026-08-01T15:00:00+00:00",
        "scraped_at": "2026-07-30T12:00:00+00:00",
        "odds_home": 2.0,
    }

    db.insert_odds([record])
    db.insert_odds([{**record, "odds_home": 1.9}])

    with db.engine.connect() as connection:
        row = connection.execute(text("SELECT COUNT(*), odds_home FROM odds")).one()
    assert tuple(row) == (1, 1.9)


def test_migration_deduplicates_legacy_odds_even_without_prediction_table(tmp_path: Path) -> None:
    url = _url(tmp_path / "legacy-odds.db")
    db = Database(url)
    with db.engine.begin() as connection:
        connection.execute(
            text(
                """
                CREATE TABLE odds (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source VARCHAR(50), league_key VARCHAR(50),
                    home_team VARCHAR(100), away_team VARCHAR(100),
                    match_date VARCHAR(30), scraped_at VARCHAR(30), odds_home FLOAT
                )
                """
            )
        )
        connection.execute(
            text(
                """
                INSERT INTO odds
                    (source, league_key, home_team, away_team, match_date, scraped_at, odds_home)
                VALUES
                    ('fixture', 'league', 'A', 'B', '2026-08-01', '2026-07-30', 2.0),
                    ('fixture', 'league', 'A', 'B', '2026-08-01', '2026-07-30', 1.9)
                """
            )
        )

    migrate_database(url)

    with db.engine.connect() as connection:
        row = connection.execute(text("SELECT COUNT(*), odds_home FROM odds")).one()
    assert tuple(row) == (1, 1.9)


def test_demo_default_database_is_isolated_from_the_primary_database() -> None:
    assert demo_data.default_demo_database_url() != settings.DATABASE_URL
    assert demo_data.default_demo_database_url().endswith("/football_predictor_demo.db")


def test_demo_bootstrap_is_offline_labelled_and_idempotent(tmp_path: Path, monkeypatch) -> None:
    def reject_network(*args, **kwargs):
        raise AssertionError("demo bootstrap must not access the network")

    monkeypatch.setattr(socket, "create_connection", reject_network)
    url = _url(tmp_path / "demo.db")

    first = bootstrap_demo_data(url)
    db = Database(url)
    db.upsert_matches([{"match_id": 1, "source": "live-source", "status": "SCHEDULED"}])
    second = bootstrap_demo_data(url)

    assert first == second == {"matches": 4, "predictions": 4}
    with db.engine.connect() as connection:
        assert connection.execute(text("SELECT COUNT(*) FROM matches")).scalar_one() == 5
        run_kinds = (
            connection.execute(text("SELECT DISTINCT run_kind FROM predictions_log"))
            .scalars()
            .all()
        )
        source_labels = connection.execute(
            text(
                """
                SELECT DISTINCT source, competition_name FROM matches
                WHERE source = 'synthetic-demo'
                """
            )
        ).one()
        prediction_labels = connection.execute(
            text(
                """
                SELECT DISTINCT model_name, model_version, features_json
                FROM predictions_log WHERE run_kind = 'demo'
                """
            )
        ).one()
    assert run_kinds == ["demo"]
    assert tuple(source_labels) == ("synthetic-demo", "Synthetic Preview League")
    assert tuple(prediction_labels[:2]) == ("synthetic-demo-model", "fixture-v1")
    assert json.loads(prediction_labels.features_json) == {
        "data_source": "synthetic fixture; not real performance"
    }
