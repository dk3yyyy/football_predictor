from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from db.database import Database
from db.migrations import migrate_database


def _database(tmp_path: Path) -> Database:
    url = f"sqlite:///{tmp_path / 'route-validation.db'}"
    migrate_database(url)
    return Database(url)


@pytest.mark.parametrize(
    ("query", "field"),
    [
        ({"max_matches": "1.5"}, "max_matches"),
        ({"preview": "yes"}, "preview"),
        ({"run_kind": "backtest"}, "run_kind"),
    ],
)
def test_generation_uses_fastapi_query_validation_before_work_starts(
    tmp_path: Path,
    query: dict[str, str],
    field: str,
) -> None:
    calls: list[dict[str, object]] = []

    def generator(**kwargs) -> list[dict]:
        calls.append(kwargs)
        return []

    client = TestClient(
        create_app(
            database=_database(tmp_path),
            prediction_generator=generator,
            mutation_enabled=True,
            mutation_api_key="test-mutation-key-0000000000000001",  # pragma: allowlist secret - test-only value
            cors_origins=[],
        )
    )

    response = client.post(
        "/predictions/generate",
        params=query,
        headers={"Authorization": "Bearer test-mutation-key-0000000000000001"},
    )

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["query", field]
    assert calls == []


def test_upcoming_rejects_unknown_league_before_database_work(tmp_path: Path, monkeypatch) -> None:
    database = _database(tmp_path)
    calls: list[bool] = []
    connect = database.engine.connect

    def recording_connect():
        calls.append(True)
        return connect()

    monkeypatch.setattr(database.engine, "connect", recording_connect)
    client = TestClient(create_app(database=database, cors_origins=[]))

    response = client.get(
        "/predictions/upcoming",
        params={"league_key": "unknown_league"},
    )

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["query", "league_key"]
    assert calls == []
