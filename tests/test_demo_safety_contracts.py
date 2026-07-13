from __future__ import annotations

import json
import socket
from datetime import datetime, timezone
from pathlib import Path

import requests
import urllib3
from fastapi.testclient import TestClient
from sqlalchemy import text

import api.main as api_main
from api.main import create_app
from db.database import Database
from db.demo_data import bootstrap_demo_data, demo_report


def _url(path: Path) -> str:
    return f"sqlite:///{path}"


def _deny_network(*args, **kwargs):
    raise AssertionError("offline demo mode must not access the network")


def _assert_synthetic_notice(payload: dict) -> None:
    assert payload["data_provenance"] == "synthetic_fixture"
    assert "not real model performance" in payload["disclaimer"].lower()


def test_demo_report_labels_generated_counts_as_synthetic_fixture_data() -> None:
    report = demo_report({"matches": 4, "predictions": 4})

    assert report["mode"] == "offline_demo"
    assert report["counts"] == {"matches": 4, "predictions": 4}
    _assert_synthetic_notice(report)


def test_demo_bootstrap_is_deterministic_without_any_http_or_socket_access(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(socket, "create_connection", _deny_network)
    monkeypatch.setattr(requests.sessions.Session, "request", _deny_network)
    monkeypatch.setattr(urllib3.connectionpool.HTTPConnectionPool, "urlopen", _deny_network)
    monkeypatch.setattr(urllib3.connectionpool.HTTPSConnectionPool, "urlopen", _deny_network)
    url = _url(tmp_path / "offline-demo.db")

    first_counts = bootstrap_demo_data(url)
    database = Database(url)
    with database.engine.connect() as connection:
        first_rows = (
            connection.execute(
                text(
                    """
                SELECT match_id, run_kind, run_id, model_name, model_version,
                       pred_home_win, pred_draw, pred_away_win, features_json
                FROM predictions_log
                ORDER BY match_id
                """
                )
            )
            .mappings()
            .all()
        )

    second_counts = bootstrap_demo_data(url)
    with database.engine.connect() as connection:
        second_rows = (
            connection.execute(
                text(
                    """
                SELECT match_id, run_kind, run_id, model_name, model_version,
                       pred_home_win, pred_draw, pred_away_win, features_json
                FROM predictions_log
                ORDER BY match_id
                """
                )
            )
            .mappings()
            .all()
        )

    assert first_counts == second_counts == {"matches": 4, "predictions": 4}
    assert [dict(row) for row in first_rows] == [dict(row) for row in second_rows]
    assert {row["run_kind"] for row in second_rows} == {"demo"}
    assert {json.loads(row["features_json"])["data_source"] for row in second_rows} == {
        "synthetic fixture; not real performance"
    }


def test_demo_upcoming_response_remains_available_and_explicitly_synthetic(
    tmp_path: Path, monkeypatch
) -> None:
    class FutureDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2090, 1, 1, tzinfo=timezone.utc)

    monkeypatch.setattr(api_main, "datetime", FutureDatetime)
    database = Database(_url(tmp_path / "demo-upcoming.db"))
    bootstrap_demo_data(str(database.engine.url))
    client = TestClient(create_app(database=database, cors_origins=[]))

    response = client.get("/predictions/upcoming", params={"run_kind": "demo"})

    assert response.status_code == 200
    assert response.json()["predictions"]
    _assert_synthetic_notice(response.json())


def test_demo_metrics_cannot_be_presented_as_genuine_model_performance(tmp_path: Path) -> None:
    database = Database(_url(tmp_path / "demo-metrics.db"))
    bootstrap_demo_data(str(database.engine.url))
    client = TestClient(create_app(database=database, cors_origins=[]))

    response = client.get(
        "/metrics",
        params={
            "model_name": "synthetic-demo-model",
            "model_version": "fixture-v1",
            "artifact_id": "synthetic-fixture-v1",
            "run_kind": "demo",
        },
    )

    assert response.status_code == 200
    assert response.json()["run_kind"] == "demo"
    assert response.json()["message"] == "Synthetic demo rows are not performance evidence."
    assert "total_evaluations" not in response.json()
    assert "correct_predictions" not in response.json()
    assert "accuracy_pct" not in response.json()
    _assert_synthetic_notice(response.json())
