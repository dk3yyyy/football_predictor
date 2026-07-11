from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from api.main import create_app
from db.database import Database
from db.migrations import migrate_database


def _database(tmp_path: Path) -> Database:
    url = f"sqlite:///{tmp_path / 'api.db'}"
    migrate_database(url)
    return Database(url)


def _client(
    db: Database,
    *,
    enabled: bool = False,
    key: str | None = None,
    generator=lambda: [],
    origins: list[str] | None = None,
    raise_server_exceptions: bool = True,
) -> TestClient:
    app = create_app(
        database=db,
        prediction_generator=generator,
        mutation_enabled=enabled,
        mutation_api_key=key,
        cors_origins=origins or [],
    )
    return TestClient(app, raise_server_exceptions=raise_server_exceptions)


def test_health_is_liveness_and_readiness_checks_schema(tmp_path: Path) -> None:
    db = _database(tmp_path)
    client = _client(db)

    assert client.get("/health").status_code == 200
    assert client.get("/ready").json() == {"status": "ready"}

    missing = Database(f"sqlite:///{tmp_path / 'missing.db'}")
    response = _client(missing).get("/ready")
    assert response.status_code == 503
    assert response.json() == {"detail": "Database is not ready."}


def test_generation_is_disabled_by_default(tmp_path: Path) -> None:
    response = _client(_database(tmp_path)).post("/predictions/generate")

    assert response.status_code == 404


def test_generation_requires_bearer_key_and_accepts_correct_key(tmp_path: Path) -> None:
    calls: list[bool] = []

    def generator() -> list[dict]:
        calls.append(True)
        return [{"match_id": 1}]

    client = _client(_database(tmp_path), enabled=True, key="preview-secret", generator=generator)

    assert client.post("/predictions/generate").status_code == 401
    assert (
        client.post(
            "/predictions/generate", headers={"Authorization": "Bearer wrong-secret"}
        ).status_code
        == 403
    )
    response = client.post(
        "/predictions/generate", headers={"Authorization": "Bearer preview-secret"}
    )
    assert response.status_code == 200
    assert response.json() == {"status": "success", "generated_count": 1}
    assert calls == [True]


def test_generation_rejects_overlap(tmp_path: Path) -> None:
    app = create_app(
        database=_database(tmp_path),
        prediction_generator=lambda: [],
        mutation_enabled=True,
        mutation_api_key="secret",  # pragma: allowlist secret - test-only value
        cors_origins=[],
    )
    assert app.state.generation_lock.acquire(blocking=False)
    try:
        response = TestClient(app).post(
            "/predictions/generate", headers={"Authorization": "Bearer secret"}
        )
    finally:
        app.state.generation_lock.release()

    assert response.status_code == 409


def test_generation_returns_generic_error_and_logs_exception(tmp_path: Path, caplog) -> None:
    def generator() -> list[dict]:
        raise RuntimeError("private model path /secret/model.joblib")

    client = _client(
        _database(tmp_path),
        enabled=True,
        key="secret",
        generator=generator,
        raise_server_exceptions=False,
    )

    response = client.post("/predictions/generate", headers={"Authorization": "Bearer secret"})

    assert response.status_code == 500
    assert response.json() == {"detail": "Prediction generation failed."}
    assert "/secret/model.joblib" not in response.text
    assert "Prediction generation failed" in caplog.text
    assert response.headers["x-request-id"] in caplog.text


def test_cors_uses_explicit_allowlist_without_credentials(tmp_path: Path) -> None:
    client = _client(_database(tmp_path), origins=["http://localhost:8501"])
    headers = {
        "Origin": "http://localhost:8501",
        "Access-Control-Request-Method": "GET",
    }

    allowed = client.options("/predictions/upcoming", headers=headers)
    denied = client.options(
        "/predictions/upcoming",
        headers={**headers, "Origin": "https://untrusted.example"},
    )

    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:8501"
    assert "access-control-allow-credentials" not in allowed.headers
    assert "access-control-allow-origin" not in denied.headers


def test_upcoming_queries_are_bounded_validated_and_live_by_default(tmp_path: Path) -> None:
    db = _database(tmp_path)
    base = {
        "home_team": "A",
        "away_team": "B",
        "match_date": "2099-01-01T00:00:00+00:00",
        "league_key": "premier_league",
        "model_name": "model",
        "model_version": "1",
        "run_id": "run",
        "pred_home_win": 0.5,
        "pred_draw": 0.3,
        "pred_away_win": 0.2,
    }
    db.log_prediction({**base, "match_id": 1, "run_kind": "live"})
    db.log_prediction({**base, "match_id": 2, "run_kind": "backtest"})
    client = _client(db)

    response = client.get("/predictions/upcoming", params={"limit": 1})

    assert response.status_code == 200
    assert [item["match_id"] for item in response.json()["predictions"]] == [1]
    assert client.get("/predictions/upcoming", params={"limit": 0}).status_code == 422
    assert client.get("/predictions/upcoming", params={"limit": 101}).status_code == 422
    assert (
        client.get("/predictions/upcoming", params={"league_key": "bad league!"}).status_code == 422
    )


def test_metrics_do_not_mix_backtest_into_live_results(tmp_path: Path) -> None:
    db = _database(tmp_path)
    base = {
        "home_team": "A",
        "away_team": "B",
        "match_date": "2026-01-01T00:00:00+00:00",
        "league_key": "premier_league",
        "model_name": "model",
        "model_version": "1",
        "run_id": "run",
        "pred_home_win": 0.5,
        "pred_draw": 0.3,
        "pred_away_win": 0.2,
        "actual_winner": "HOME_TEAM",
    }
    db.log_prediction({**base, "match_id": 1, "run_kind": "live", "correct": True})
    db.log_prediction({**base, "match_id": 2, "run_kind": "backtest", "correct": False})

    response = _client(db).get("/metrics", params={"model_name": "model"})

    assert response.json()["total_evaluations"] == 1
    assert response.json()["accuracy_pct"] == 100.0
