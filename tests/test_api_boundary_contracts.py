from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from db.database import Database
from db.migrations import migrate_database
from models.predict import get_predictions


def _database(tmp_path: Path, name: str = "boundary.db") -> Database:
    url = f"sqlite:///{tmp_path / name}"
    migrate_database(url)
    return Database(url)


def _generation_client(
    database: Database,
    generator,
    *,
    key: str = "test-mutation-key-0000000000000001",
) -> TestClient:
    app = create_app(
        database=database,
        prediction_generator=generator,
        mutation_enabled=True,
        mutation_api_key=key,
        cors_origins=[],
    )
    return TestClient(app)


def test_generation_rejects_empty_bearer_credential_before_work_starts(tmp_path: Path) -> None:
    calls: list[dict[str, object]] = []

    def generator(**kwargs) -> list[dict]:
        calls.append(kwargs)
        return []

    client = _generation_client(_database(tmp_path), generator)

    response = client.post("/predictions/generate", headers={"Authorization": "Bearer "})

    assert response.status_code == 401
    assert response.json() == {"detail": "Bearer authentication required."}
    assert calls == []


def test_generation_rejects_request_body_before_work_starts(tmp_path: Path) -> None:
    calls: list[dict[str, object]] = []

    def generator(**kwargs) -> list[dict]:
        calls.append(kwargs)
        return []

    client = _generation_client(_database(tmp_path), generator)

    response = client.post(
        "/predictions/generate",
        json={"preview": True},
        headers={"Authorization": "Bearer test-mutation-key-0000000000000001"},
    )

    assert response.status_code == 422
    assert calls == []


def test_generation_rejects_unknown_query_before_work_starts(tmp_path: Path) -> None:
    calls: list[dict[str, object]] = []

    def generator(**kwargs) -> list[dict]:
        calls.append(kwargs)
        return []

    client = _generation_client(_database(tmp_path), generator)

    response = client.post(
        "/predictions/generate",
        params={"run_kind": "backtest"},
        headers={"Authorization": "Bearer test-mutation-key-0000000000000001"},
    )

    assert response.status_code == 422
    assert calls == []


def test_cors_is_off_by_default_and_rejects_wildcard_configuration(
    tmp_path: Path, monkeypatch
) -> None:
    database = _database(tmp_path)
    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    app = create_app(database=database, prediction_generator=lambda **_kwargs: [])
    client = TestClient(app)

    response = client.options(
        "/predictions/upcoming",
        headers={
            "Origin": "https://untrusted.example",
            "Access-Control-Request-Method": "GET",
        },
    )

    assert "access-control-allow-origin" not in response.headers
    assert "access-control-allow-credentials" not in response.headers
    with pytest.raises(ValueError, match="explicit"):
        create_app(
            database=database,
            prediction_generator=lambda **_kwargs: [],
            cors_origins=["*"],
        )


class _GoalModel:
    def __init__(self, value: float) -> None:
        self.value = value

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.full(len(frame), self.value)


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
    home_goal_model = _GoalModel(1.5)
    away_goal_model = _GoalModel(0.8)
    outcome_model = _OutcomeModel()
    metadata = {
        "model_name": "boundary-model",
        "model_version": "1.0",
        "training_cutoff": "2026-01-01T00:00:00+00:00",
        "schema_version": "3",
        "build_id": "b" * 64,
        "probability_ensemble": {
            "strategy": "fixed-linear-blend",
            "classifier_weight": 1.0,
            "poisson_weight": 0.0,
            "poisson_max_goals": 10,
        },
    }

    def validate_base_features(self, frame: pd.DataFrame) -> None:
        assert list(frame.columns) == self.feature_names


class _BoundRecordingPipeline:
    def __init__(self) -> None:
        self.max_matches: int | None = None

    def build_fixtures_predict_set(self, max_matches: int | None = None) -> pd.DataFrame:
        self.max_matches = max_matches
        return pd.DataFrame(
            [
                {
                    "match_id": 901,
                    "source": "fixture",
                    "home_team_name": "Home",
                    "away_team_name": "Away",
                    "utc_date": pd.Timestamp("2026-09-01T15:00:00Z"),
                    "feature_data_cutoff": pd.Timestamp("2026-07-01T15:00:00Z"),
                    "league_key": "premier_league",
                    "rating": 1.0,
                }
            ]
        )


def test_preview_skips_persistence_side_effect(tmp_path: Path, monkeypatch) -> None:
    database = _database(tmp_path, "preview-boundary.db")
    persistence_calls: list[list[dict]] = []
    monkeypatch.setattr(database, "log_predictions", persistence_calls.append)

    predictions = get_predictions(
        database=database,
        bundle=_Bundle(),
        pipeline=_BoundRecordingPipeline(),
        persist=False,
        max_matches=1,
    )

    assert len(predictions) == 1
    assert persistence_calls == []


def test_generation_pushes_match_bound_into_fixture_loading_before_work_starts(
    tmp_path: Path,
) -> None:
    database = _database(tmp_path, "bounded-generation.db")
    pipeline = _BoundRecordingPipeline()

    predictions = get_predictions(
        database=database,
        bundle=_Bundle(),
        pipeline=pipeline,
        persist=False,
        max_matches=1,
    )

    assert len(predictions) == 1
    assert pipeline.max_matches == 1
