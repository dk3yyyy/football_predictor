"""Explicit schema migration entry points used by CLIs and tests."""

from __future__ import annotations

import sqlite3
from importlib import resources
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect, text

from config.settings import DATABASE_URL
from db.database import metadata as application_metadata

HEAD_REVISION = "0002_artifact_identity"
EXPECTED_COLUMNS = {
    table_name: frozenset(column.name for column in table.columns)
    for table_name, table in application_metadata.tables.items()
}
EXPECTED_UNIQUE_CONSTRAINTS = {
    "matches": {"uq_match_source"},
    "standings": {"uq_standing_snapshot"},
    "teams": set(),
    "xg_stats": {"uq_xg_snapshot"},
    "odds": {"uq_odds_snapshot"},
    "predictions_log": {"uq_prediction_identity"},
}
EXPECTED_CHECK_CONSTRAINTS = {
    "predictions_log": {"ck_prediction_run_kind", "ck_prediction_actual_winner"}
}


def validate_schema_connection(connection) -> None:
    """Reject a revision stamp that does not match the schema the application requires."""
    inspector = inspect(connection)
    errors: list[str] = []
    tables = set(inspector.get_table_names())
    required_tables = set(EXPECTED_COLUMNS) | {"alembic_version"}
    if missing_tables := required_tables - tables:
        errors.append(f"missing tables: {sorted(missing_tables)}")
    for table_name, required_columns in EXPECTED_COLUMNS.items():
        if table_name not in tables:
            continue
        columns = {column["name"] for column in inspector.get_columns(table_name)}
        if missing_columns := required_columns - columns:
            errors.append(f"{table_name} missing columns: {sorted(missing_columns)}")
    for table_name, expected_names in EXPECTED_UNIQUE_CONSTRAINTS.items():
        if table_name not in tables:
            continue
        actual_names = {
            constraint["name"]
            for constraint in inspector.get_unique_constraints(table_name)
            if constraint.get("name")
        }
        if missing_names := expected_names - actual_names:
            errors.append(f"{table_name} missing unique constraints: {sorted(missing_names)}")
    for table_name, expected_names in EXPECTED_CHECK_CONSTRAINTS.items():
        if table_name not in tables:
            continue
        actual_names = {
            constraint["name"]
            for constraint in inspector.get_check_constraints(table_name)
            if constraint.get("name")
        }
        if missing_names := expected_names - actual_names:
            errors.append(f"{table_name} missing check constraints: {sorted(missing_names)}")
    if errors:
        raise RuntimeError("schema compatibility validation failed: " + "; ".join(errors))


def _prepare_sqlite_migration(url: str) -> None:
    if not url.startswith("sqlite:///") or url.endswith(":memory:"):
        return
    database_path = Path(url.removeprefix("sqlite:///"))
    database_path.parent.mkdir(parents=True, exist_ok=True)
    if not database_path.is_file() or database_path.stat().st_size == 0:
        return
    with sqlite3.connect(database_path) as connection:
        has_version_table = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='alembic_version'"
        ).fetchone()
        revision = (
            connection.execute("SELECT version_num FROM alembic_version").fetchone()[0]
            if has_version_table
            else None
        )
    if revision == HEAD_REVISION:
        return
    backup_path = Path(f"{database_path}.pre-{HEAD_REVISION}.bak")
    if not backup_path.exists():
        backup_path.touch(mode=0o600, exist_ok=False)
        backup_path.chmod(0o600)
        try:
            with (
                sqlite3.connect(database_path) as source,
                sqlite3.connect(backup_path) as backup,
            ):
                source.backup(backup)
                integrity = backup.execute("PRAGMA integrity_check").fetchone()
                if integrity is None or integrity[0] != "ok":
                    raise RuntimeError("SQLite migration backup failed its integrity check")
        except Exception:
            backup_path.unlink(missing_ok=True)
            raise


def migrate_database(url: str = DATABASE_URL) -> str:
    """Upgrade ``url`` to the current schema without mutating on normal connection."""
    _prepare_sqlite_migration(url)
    config = Config()
    config.attributes["configure_logger"] = False
    config.set_main_option("script_location", str(resources.files("migrations")))
    config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    command.upgrade(config, "head")
    engine = create_engine(url, future=True)
    try:
        with engine.connect() as connection:
            revision = connection.execute(text("SELECT version_num FROM alembic_version"))
            current_revision = str(revision.scalar_one())
            if current_revision != HEAD_REVISION:
                raise RuntimeError(
                    f"schema compatibility validation failed: expected {HEAD_REVISION}, "
                    f"found {current_revision}"
                )
            validate_schema_connection(connection)
            return current_revision
    finally:
        engine.dispose()


if __name__ == "__main__":
    print(migrate_database())
