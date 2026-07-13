from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from pathlib import Path
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from api.main import create_app
from db.database import Database
from db.migrations import HEAD_REVISION, migrate_database


def _database(tmp_path: Path) -> Database:
    url = f"sqlite:///{tmp_path / 'api.db'}"
    migrate_database(url)
    return Database(url)


def _client(
    db: Database,
    *,
    enabled: bool = False,
    key: str | None = None,
    generator=lambda **_kwargs: [],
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


def test_readiness_rejects_a_head_stamped_incomplete_schema(tmp_path: Path) -> None:
    database_path = tmp_path / "false-head-api.db"
    with closing(sqlite3.connect(database_path)) as connection, connection:
        connection.execute("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)")
        connection.execute("INSERT INTO alembic_version VALUES (?)", (HEAD_REVISION,))

    response = _client(Database(f"sqlite:///{database_path}")).get("/ready")

    assert response.status_code == 503
    assert response.json() == {"detail": "Database is not ready."}


def test_readiness_rejects_same_name_constraint_definition_drift(tmp_path: Path) -> None:
    database_path = tmp_path / "same-name-drift-api.db"
    migrate_database(f"sqlite:///{database_path}")
    with closing(sqlite3.connect(database_path)) as connection, connection:
        schema = connection.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='predictions_log'"
        ).fetchone()[0]
        expected = "UNIQUE (source, match_id, model_name, model_version, run_kind, artifact_id)"
        assert expected in schema
        connection.execute("PRAGMA writable_schema = ON")
        connection.execute(
            "UPDATE sqlite_master SET sql = ? WHERE type='table' AND name='predictions_log'",
            (schema.replace(expected, "UNIQUE (match_id)"),),
        )
        connection.execute("PRAGMA writable_schema = OFF")
        schema_version = connection.execute("PRAGMA schema_version").fetchone()[0]
        connection.execute(f"PRAGMA schema_version = {schema_version + 1}")

    response = _client(Database(f"sqlite:///{database_path}")).get("/ready")

    assert response.status_code == 503
    assert response.json() == {"detail": "Database is not ready."}


def test_generation_is_disabled_by_default(tmp_path: Path) -> None:
    client = _client(_database(tmp_path))
    response = client.post("/predictions/generate")

    assert response.status_code == 404
    assert client.post("/predictions/generate", params={"max_matches": 0}).status_code == 404


def test_generation_is_unavailable_when_enabled_with_a_weak_key(tmp_path: Path) -> None:
    calls: list[dict[str, object]] = []

    def generator(**kwargs) -> list[dict]:
        calls.append(kwargs)
        return []

    client = _client(
        _database(tmp_path),
        enabled=True,
        key="x",
        generator=generator,
    )

    response = client.post("/predictions/generate", headers={"Authorization": "Bearer x"})

    assert response.status_code == 503
    assert response.json() == {"detail": "Mutation endpoint is unavailable."}
    assert calls == []


def test_generation_requires_bearer_key_and_accepts_correct_key(tmp_path: Path) -> None:
    calls: list[dict[str, object]] = []

    def generator(**kwargs) -> list[dict]:
        calls.append(kwargs)
        return [{"match_id": 1}]

    client = _client(
        _database(tmp_path),
        enabled=True,
        key="test-preview-mutation-key-0000000001",
        generator=generator,
    )

    assert client.post("/predictions/generate").status_code == 401
    assert (
        client.post(
            "/predictions/generate", headers={"Authorization": "Bearer wrong-secret"}
        ).status_code
        == 403
    )
    response = client.post(
        "/predictions/generate",
        headers={"Authorization": "Bearer test-preview-mutation-key-0000000001"},
    )
    assert response.status_code == 200
    assert response.json() == {"status": "success", "generated_count": 1}
    assert calls == [{"persist": True, "max_matches": 100}]


def test_generation_lease_heartbeat_renews_during_long_running_work(
    tmp_path: Path, monkeypatch
) -> None:
    database = _database(tmp_path)
    renewals: list[str] = []
    original_renew = database.renew_job_lease

    def renew(job_name: str, owner_id: str, **kwargs) -> bool:
        renewals.append(owner_id)
        return original_renew(job_name, owner_id, **kwargs)

    monkeypatch.setattr(database, "renew_job_lease", renew)

    def generator(*, persist: bool, max_matches: int, lease_guard) -> list[dict]:
        time.sleep(0.03)
        lease_guard()
        return []

    app = create_app(
        database=database,
        prediction_generator=generator,
        mutation_enabled=True,
        mutation_api_key="test-mutation-key-0000000000000001",  # pragma: allowlist secret - test-only value
        cors_origins=[],
        generation_lease_ttl_seconds=1,
        generation_heartbeat_interval_seconds=0.01,
    )
    response = TestClient(app).post(
        "/predictions/generate",
        headers={"Authorization": "Bearer test-mutation-key-0000000000000001"},
    )

    assert response.status_code == 200
    assert renewals


def test_generation_lease_loss_fences_persistence_boundary(tmp_path: Path, monkeypatch) -> None:
    database = _database(tmp_path)
    writes: list[str] = []
    monkeypatch.setattr(database, "renew_job_lease", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(database, "owns_job_lease", lambda *_args, **_kwargs: False)

    def generator(*, persist: bool, max_matches: int, lease_guard) -> list[dict]:
        assert persist is True
        assert max_matches == 100
        time.sleep(0.03)
        lease_guard()
        writes.append("persisted")
        return []

    app = create_app(
        database=database,
        prediction_generator=generator,
        mutation_enabled=True,
        mutation_api_key="test-mutation-key-0000000000000001",  # pragma: allowlist secret - test-only value
        cors_origins=[],
        generation_lease_ttl_seconds=1,
        generation_heartbeat_interval_seconds=0.01,
    )
    response = TestClient(app, raise_server_exceptions=False).post(
        "/predictions/generate",
        headers={"Authorization": "Bearer test-mutation-key-0000000000000001"},
    )

    assert response.status_code == 500
    assert writes == []


def test_generation_fence_rejects_ownership_transfer_after_guard(
    tmp_path: Path, monkeypatch
) -> None:
    database = _database(tmp_path)
    original_owns = database.owns_job_lease
    transferred = False
    received_fences: list[object] = []

    def transfer_after_successful_check(job_name: str, owner_id: str) -> bool:
        nonlocal transferred
        owns = original_owns(job_name, owner_id)
        if owns and not transferred:
            with database.engine.begin() as connection:
                connection.execute(
                    text(
                        "UPDATE job_leases SET owner_id='other-owner', expires_at=9999999999 "
                        "WHERE job_name=:job_name"
                    ),
                    {"job_name": job_name},
                )
            transferred = True
        return owns

    monkeypatch.setattr(database, "owns_job_lease", transfer_after_successful_check)

    def generator(*, persist: bool, max_matches: int, lease_guard, lease_fence=None) -> list[dict]:
        assert persist is True
        assert max_matches == 100
        received_fences.append(lease_fence)
        lease_guard()
        database.log_predictions(
            [
                {
                    "match_id": 1,
                    "source": "fixture",
                    "match_date": "2026-08-15T15:00:00+00:00",
                    "model_name": "model",
                    "model_version": "1",
                    "run_kind": "live",
                    "run_id": "run",
                    "artifact_id": "artifact",
                    "feature_data_cutoff": "2026-08-01T00:00:00+00:00",
                    "pred_home_win": 0.6,
                    "pred_draw": 0.2,
                    "pred_away_win": 0.2,
                    "created_at": "2026-08-02T00:00:00+00:00",
                }
            ],
            lease_fence=lease_fence,
        )
        return []

    app = create_app(
        database=database,
        prediction_generator=generator,
        mutation_enabled=True,
        mutation_api_key="test-mutation-key-0000000000000001",  # pragma: allowlist secret - test-only value
        cors_origins=[],
    )
    response = TestClient(app, raise_server_exceptions=False).post(
        "/predictions/generate",
        headers={"Authorization": "Bearer test-mutation-key-0000000000000001"},
    )

    assert response.status_code == 500
    assert transferred
    assert len(received_fences) == 1
    assert received_fences[0] is not None
    with database.engine.connect() as connection:
        assert connection.execute(text("SELECT COUNT(*) FROM predictions_log")).scalar_one() == 0


def test_generation_openapi_declares_required_bearer_authentication(tmp_path: Path) -> None:
    schema = (
        _client(_database(tmp_path), enabled=True, key="test-mutation-key-0000000000000001")
        .get("/openapi.json")
        .json()
    )

    security_schemes = schema["components"]["securitySchemes"]
    assert security_schemes["MutationBearer"] == {"type": "http", "scheme": "bearer"}
    assert schema["paths"]["/predictions/generate"]["post"]["security"] == [{"MutationBearer": []}]


def test_generation_preview_is_authorized_but_never_persists(tmp_path: Path) -> None:
    calls: list[dict[str, object]] = []

    def generator(**kwargs) -> list[dict]:
        calls.append(kwargs)
        return [{"match_id": 1}, {"match_id": 2}]

    client = _client(
        _database(tmp_path),
        enabled=True,
        key="test-mutation-key-0000000000000001",
        generator=generator,
    )

    unauthorized = client.post("/predictions/generate", params={"preview": True, "max_matches": 0})
    response = client.post(
        "/predictions/generate",
        params={"preview": True, "max_matches": 2},
        headers={"Authorization": "Bearer test-mutation-key-0000000000000001"},
    )

    assert unauthorized.status_code == 401
    assert response.status_code == 200
    assert response.json() == {"status": "preview", "generated_count": 2}
    assert calls == [{"persist": False, "max_matches": 2}]


def test_generation_batch_size_is_bounded_before_work_starts(tmp_path: Path) -> None:
    calls: list[dict[str, object]] = []

    def generator(**kwargs) -> list[dict]:
        calls.append(kwargs)
        return []

    client = _client(
        _database(tmp_path),
        enabled=True,
        key="test-mutation-key-0000000000000001",
        generator=generator,
    )
    headers = {"Authorization": "Bearer test-mutation-key-0000000000000001"}

    assert (
        client.post("/predictions/generate", params={"max_matches": 0}, headers=headers).status_code
        == 422
    )
    assert (
        client.post(
            "/predictions/generate", params={"max_matches": 101}, headers=headers
        ).status_code
        == 422
    )
    assert calls == []


def test_generation_rejects_overlap(tmp_path: Path) -> None:
    app = create_app(
        database=_database(tmp_path),
        prediction_generator=lambda **_kwargs: [],
        mutation_enabled=True,
        mutation_api_key="test-mutation-key-0000000000000001",  # pragma: allowlist secret - test-only value
        cors_origins=[],
    )
    assert app.state.generation_lock.acquire(blocking=False)
    try:
        response = TestClient(app).post(
            "/predictions/generate",
            headers={"Authorization": "Bearer test-mutation-key-0000000000000001"},
        )
    finally:
        app.state.generation_lock.release()

    assert response.status_code == 409


def test_generation_rejects_lease_held_by_another_app_instance(tmp_path: Path) -> None:
    database = _database(tmp_path)
    app = create_app(
        database=database,
        prediction_generator=lambda **_kwargs: [],
        mutation_enabled=True,
        mutation_api_key="test-mutation-key-0000000000000001",  # pragma: allowlist secret - test-only value
        cors_origins=[],
    )
    assert database.acquire_job_lease("prediction-generation", "other-process", ttl_seconds=60)

    response = TestClient(app).post(
        "/predictions/generate",
        headers={"Authorization": "Bearer test-mutation-key-0000000000000001"},
    )

    assert response.status_code == 409
    assert response.json() == {"detail": "Prediction generation is already running."}


def test_generation_returns_generic_error_and_logs_exception(tmp_path: Path, caplog) -> None:
    def generator(**_kwargs) -> list[dict]:
        raise RuntimeError("private model path /secret/model.joblib")

    client = _client(
        _database(tmp_path),
        enabled=True,
        key="test-mutation-key-0000000000000001",
        generator=generator,
        raise_server_exceptions=False,
    )

    response = client.post(
        "/predictions/generate",
        headers={"Authorization": "Bearer test-mutation-key-0000000000000001"},
    )

    assert response.status_code == 500
    assert response.json() == {"detail": "Prediction generation failed."}
    assert "/secret/model.joblib" not in response.text
    assert "Prediction generation failed" in caplog.text
    assert response.headers["x-request-id"] in caplog.text
    assert "/secret/model.joblib" not in caplog.text


def test_unexpected_read_error_is_generic_and_logged_with_request_id(
    tmp_path: Path, caplog, monkeypatch
) -> None:
    db = _database(tmp_path)

    def fail_connect():
        raise RuntimeError("private database path /secret/api.db")

    monkeypatch.setattr(db.engine, "connect", fail_connect)
    client = _client(db, raise_server_exceptions=False)

    response = client.get("/predictions/upcoming", headers={"X-Request-ID": "test-request"})

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error."}
    assert "/secret/api.db" not in response.text
    assert response.headers["x-request-id"] == "test-request"
    assert "Unhandled API exception request_id=test-request" in caplog.text
    assert "RuntimeError" in caplog.text
    assert "private database path /secret/api.db" not in caplog.text
    record = next(
        item for item in caplog.records if item.message.startswith("Unhandled API exception")
    )
    assert getattr(record, "request_id") == "test-request"
    assert getattr(record, "request_method") == "GET"
    assert getattr(record, "request_path") == "/predictions/upcoming"
    assert getattr(record, "exception_type") == "RuntimeError"
    assert getattr(record, "exception_frames")
    assert record.exc_info is None


def test_untrusted_request_id_is_replaced_before_logging(tmp_path: Path, caplog) -> None:
    sensitive_request_id = "token-" + ("sensitive" * 20)

    def generator(**_kwargs) -> list[dict]:
        raise RuntimeError("provider payload must stay private")

    client = _client(
        _database(tmp_path),
        enabled=True,
        key="test-mutation-key-0000000000000001",
        generator=generator,
        raise_server_exceptions=False,
    )

    response = client.post(
        "/predictions/generate",
        headers={
            "Authorization": "Bearer test-mutation-key-0000000000000001",
            "X-Request-ID": sensitive_request_id,
        },
    )

    request_id = response.headers["x-request-id"]
    UUID(request_id)
    assert request_id != sensitive_request_id
    assert sensitive_request_id not in caplog.text
    assert "provider payload must stay private" not in caplog.text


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


def test_cors_normalizes_configured_origins_and_rejects_disguised_wildcard(
    tmp_path: Path,
) -> None:
    database = _database(tmp_path)
    app = create_app(
        database=database,
        prediction_generator=lambda **_kwargs: [],
        cors_origins=["  http://localhost:8501  ", "http://localhost:8501"],
    )
    response = TestClient(app).options(
        "/predictions/upcoming",
        headers={
            "Origin": "http://localhost:8501",
            "Access-Control-Request-Method": "GET",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:8501"
    with pytest.raises(ValueError, match="explicit"):
        create_app(
            database=database,
            prediction_generator=lambda **_kwargs: [],
            cors_origins=[" * "],
        )


def test_upcoming_queries_are_bounded_validated_and_live_by_default(tmp_path: Path) -> None:
    db = _database(tmp_path)
    base = {
        "source": "fixture",
        "home_team": "A",
        "away_team": "B",
        "match_date": "2099-01-01T00:00:00+00:00",
        "league_key": "premier_league",
        "model_name": "model",
        "model_version": "1",
        "run_id": "run",
        "artifact_id": "artifact-1",
        "feature_data_cutoff": "2025-12-31T00:00:00+00:00",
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
    assert set(response.json()["predictions"][0]) == {
        "source",
        "match_id",
        "home_team",
        "away_team",
        "match_date",
        "league_key",
        "model_name",
        "model_version",
        "run_kind",
        "feature_data_cutoff",
        "pred_home_win",
        "pred_draw",
        "pred_away_win",
        "pred_home_goals",
        "pred_away_goals",
        "confidence",
        "created_at",
    }
    assert {"id", "run_id", "artifact_id", "features_json"}.isdisjoint(
        response.json()["predictions"][0]
    )
    assert client.get("/predictions/upcoming", params={"limit": 0}).status_code == 422
    assert client.get("/predictions/upcoming", params={"limit": 101}).status_code == 422
    assert (
        client.get("/predictions/upcoming", params={"league_key": "bad league!"}).status_code == 422
    )
    assert client.get("/predictions/upcoming", params={"run_kind": "backtest"}).status_code == 422
    assert client.get("/predictions/upcoming", params={"page_size": 10}).status_code == 422


def test_metrics_do_not_mix_backtest_into_live_results(tmp_path: Path) -> None:
    db = _database(tmp_path)
    base = {
        "source": "fixture",
        "home_team": "A",
        "away_team": "B",
        "match_date": "2026-01-01T00:00:00+00:00",
        "league_key": "premier_league",
        "model_name": "model",
        "model_version": "1",
        "run_id": "run",
        "artifact_id": "artifact-1",
        "feature_data_cutoff": "2025-12-30T00:00:00+00:00",
        "pred_home_win": 0.5,
        "pred_draw": 0.3,
        "pred_away_win": 0.2,
        "actual_winner": "HOME_TEAM",
        "created_at": "2025-12-31T00:00:00+00:00",
    }
    db.log_prediction({**base, "match_id": 1, "run_kind": "live", "correct": True})
    db.log_prediction({**base, "match_id": 2, "run_kind": "backtest", "correct": False})
    db.log_prediction(
        {
            **base,
            "match_id": 3,
            "model_version": "2",
            "run_kind": "live",
            "correct": False,
        }
    )

    client = _client(db)
    response = client.get(
        "/metrics",
        params={"model_name": "model", "model_version": "1", "artifact_id": "artifact-1"},
    )

    assert response.json()["total_evaluations"] == 1
    assert response.json()["accuracy_pct"] == 100.0
    assert response.json()["model_version"] == "1"
    assert client.get("/metrics", params={"model_name": "model"}).status_code == 422
    assert (
        client.get(
            "/metrics",
            params={"model_name": "bad model!", "model_version": "1", "artifact_id": "artifact-1"},
        ).status_code
        == 422
    )
    assert (
        client.get(
            "/metrics",
            params={
                "model_name": "model",
                "model_version": "1",
                "artifact_id": "artifact-1",
                "limit": 10,
            },
        ).status_code
        == 422
    )


def test_api_metrics_exclude_historical_post_kickoff_live_rows(tmp_path: Path) -> None:
    db = _database(tmp_path)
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
                    99, 'fixture', '2026-01-01T15:00:00+00:00', 'model', '1', 'live',
                    'post-kickoff', 'post-kickoff', 0.6, 0.2, 0.2, 'HOME_TEAM', 1,
                    '2026-01-01T15:00:00+00:00'
                )
                """
            )
        )
        connection.exec_driver_sql("PRAGMA ignore_check_constraints = OFF")

    response = _client(db).get(
        "/metrics",
        params={"model_name": "model", "model_version": "1", "artifact_id": "artifact-1"},
    )

    assert response.status_code == 200
    assert response.json()["message"] == "No evaluated predictions yet."


def test_api_upcoming_excludes_historical_invalid_live_rows(tmp_path: Path) -> None:
    db = _database(tmp_path)
    with db.engine.begin() as connection:
        connection.exec_driver_sql("PRAGMA ignore_check_constraints = ON")
        connection.execute(
            text(
                """
                INSERT INTO predictions_log (
                    match_id, source, match_date, model_name, model_version, run_kind, run_id, artifact_id,
                    pred_home_win, pred_draw, pred_away_win, created_at
                ) VALUES (
                    100, 'fixture', '2099-01-01T15:00:00+00:00', 'model', '1', 'live',
                    'invalid-created-at', 'invalid-created-at', 0.6, 0.2, 0.2, 'not-a-date'
                )
                """
            )
        )
        connection.exec_driver_sql("PRAGMA ignore_check_constraints = OFF")

    response = _client(db).get("/predictions/upcoming")

    assert response.status_code == 200
    assert response.json()["predictions"] == []
