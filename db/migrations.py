"""Explicit schema migration entry points used by CLIs and tests."""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from importlib import resources
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import CheckConstraint, Index, UniqueConstraint, create_engine, inspect, text

from config.settings import DATABASE_URL
from db.database import metadata as application_metadata

HEAD_REVISION = "0005_match_detail_source"
EXPECTED_COLUMNS = {
    table_name: {
        column.name: (str(column.type).upper(), column.nullable) for column in table.columns
    }
    for table_name, table in application_metadata.tables.items()
}
EXPECTED_PRIMARY_KEYS = {
    table_name: tuple(column.name for column in table.primary_key.columns)
    for table_name, table in application_metadata.tables.items()
}
EXPECTED_UNIQUE_CONSTRAINTS = {
    table_name: {
        str(constraint.name): tuple(column.name for column in constraint.columns)
        for constraint in table.constraints
        if isinstance(constraint, UniqueConstraint) and constraint.name
    }
    for table_name, table in application_metadata.tables.items()
}
EXPECTED_CHECK_CONSTRAINTS = {
    table_name: {
        str(constraint.name): re.sub(r"[\s\"`\[\]]+", "", str(constraint.sqltext)).lower()
        for constraint in table.constraints
        if isinstance(constraint, CheckConstraint) and constraint.name
    }
    for table_name, table in application_metadata.tables.items()
}
EXPECTED_INDEXES = {
    table_name: {
        str(index.name): (tuple(column.name for column in index.columns), bool(index.unique))
        for index in table.indexes
        if isinstance(index, Index) and index.name
    }
    for table_name, table in application_metadata.tables.items()
}


def validate_schema_connection(connection) -> None:
    """Reject a revision stamp that does not match the schema the application requires."""
    inspector = inspect(connection)
    errors: list[str] = []
    tables = set(inspector.get_table_names())
    required_tables = set(EXPECTED_COLUMNS) | {"alembic_version"}
    if missing_tables := required_tables - tables:
        errors.append(f"missing tables: {sorted(missing_tables)}")
    for table_name, expected_columns in EXPECTED_COLUMNS.items():
        if table_name not in tables:
            continue
        columns = {column["name"]: column for column in inspector.get_columns(table_name)}
        if missing_columns := expected_columns.keys() - columns.keys():
            errors.append(f"{table_name} missing columns: {sorted(missing_columns)}")
        for column_name, (expected_type, expected_nullable) in expected_columns.items():
            if column_name not in columns:
                continue
            actual = columns[column_name]
            actual_type = str(actual["type"]).upper()
            nullable_differs = (
                column_name not in EXPECTED_PRIMARY_KEYS[table_name]
                and actual["nullable"] != expected_nullable
            )
            if actual_type != expected_type or nullable_differs:
                errors.append(
                    f"{table_name}.{column_name} definition differs: expected "
                    f"{expected_type} nullable={expected_nullable}, found "
                    f"{actual_type} nullable={actual['nullable']}"
                )
        actual_primary_key = tuple(
            inspector.get_pk_constraint(table_name).get("constrained_columns") or ()
        )
        if actual_primary_key != EXPECTED_PRIMARY_KEYS[table_name]:
            errors.append(
                f"{table_name} primary key differs: expected "
                f"{EXPECTED_PRIMARY_KEYS[table_name]}, found {actual_primary_key}"
            )
    for table_name, expected_unique_constraints in EXPECTED_UNIQUE_CONSTRAINTS.items():
        if table_name not in tables:
            continue
        actual_unique_constraints = {
            str(constraint["name"]): tuple(constraint.get("column_names") or ())
            for constraint in inspector.get_unique_constraints(table_name)
            if constraint.get("name")
        }
        if missing_names := expected_unique_constraints.keys() - actual_unique_constraints.keys():
            errors.append(f"{table_name} missing unique constraints: {sorted(missing_names)}")
        for name, unique_columns in expected_unique_constraints.items():
            if (
                name in actual_unique_constraints
                and actual_unique_constraints[name] != unique_columns
            ):
                errors.append(
                    f"{table_name} unique constraint {name} differs: expected "
                    f"{unique_columns}, found {actual_unique_constraints[name]}"
                )
    for table_name, expected_check_constraints in EXPECTED_CHECK_CONSTRAINTS.items():
        if table_name not in tables:
            continue
        actual_check_constraints = {
            str(constraint["name"]): re.sub(
                r"[\s\"`\[\]]+", "", str(constraint.get("sqltext", ""))
            ).lower()
            for constraint in inspector.get_check_constraints(table_name)
            if constraint.get("name")
        }
        if missing_names := expected_check_constraints.keys() - actual_check_constraints.keys():
            errors.append(f"{table_name} missing check constraints: {sorted(missing_names)}")
        for name, expected_sql in expected_check_constraints.items():
            if name in actual_check_constraints and actual_check_constraints[name] != expected_sql:
                errors.append(f"{table_name} check constraint {name} differs")
    for table_name, expected_indexes in EXPECTED_INDEXES.items():
        if table_name not in tables:
            continue
        actual_indexes = {
            str(index["name"]): (
                tuple(index.get("column_names") or ()),
                bool(index.get("unique")),
            )
            for index in inspector.get_indexes(table_name)
            if index.get("name")
        }
        if missing_names := expected_indexes.keys() - actual_indexes.keys():
            errors.append(f"{table_name} missing indexes: {sorted(missing_names)}")
        for name, expected_definition in expected_indexes.items():
            if name in actual_indexes and actual_indexes[name] != expected_definition:
                errors.append(
                    f"{table_name} index {name} differs: expected {expected_definition}, "
                    f"found {actual_indexes[name]}"
                )
    if errors:
        raise RuntimeError("schema compatibility validation failed: " + "; ".join(errors))


def _prepare_sqlite_migration(url: str) -> None:
    if not url.startswith("sqlite:///") or url.endswith(":memory:"):
        return
    database_path = Path(url.removeprefix("sqlite:///"))
    database_path.parent.mkdir(parents=True, exist_ok=True)
    if not database_path.is_file() or database_path.stat().st_size == 0:
        return
    with closing(sqlite3.connect(database_path)) as connection:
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
                closing(sqlite3.connect(database_path)) as source,
                closing(sqlite3.connect(backup_path)) as backup,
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
