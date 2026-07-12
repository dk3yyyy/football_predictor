"""Explicit schema migration entry points used by CLIs and tests."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text

from config.settings import DATABASE_URL

HEAD_REVISION = "0001_harden"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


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
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["configure_logger"] = False
    config.set_main_option("script_location", str(PROJECT_ROOT / "migrations"))
    config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    command.upgrade(config, "head")
    engine = create_engine(url, future=True)
    try:
        with engine.connect() as connection:
            revision = connection.execute(text("SELECT version_num FROM alembic_version"))
            return str(revision.scalar_one())
    finally:
        engine.dispose()


if __name__ == "__main__":
    print(migrate_database())
