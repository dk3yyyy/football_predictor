from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import text

from db.database import Database
from db.migrations import migrate_database
from models.predict import get_predictions


class GoalModel:
    def __init__(self, value: float):
        self.value = value

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.full(len(frame), self.value)


class OutcomeModel:
    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return np.tile(np.array([0.2, 0.3, 0.5]), (len(frame), 1))


class Bundle:
    feature_names = ["rating"]
    outcome_feature_names = [
        "rating",
        "predicted_home_goals",
        "predicted_away_goals",
        "predicted_goal_diff",
    ]
    home_goal_model = GoalModel(1.5)
    away_goal_model = GoalModel(0.8)
    outcome_model = OutcomeModel()
    metadata = {
        "model_name": "test-model",
        "model_version": "1.0",
        "training_cutoff": "2026-01-01T00:00:00+00:00",
        "schema_version": "1",
    }

    def validate_base_features(self, frame: pd.DataFrame) -> None:
        assert list(frame.columns) == self.feature_names


class Pipeline:
    def build_fixtures_predict_set(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "match_id": 501,
                    "home_team_name": "Home",
                    "away_team_name": "Away",
                    "utc_date": pd.Timestamp("2026-09-01T15:00:00Z"),
                    "league_key": "premier_league",
                    "rating": 1.0,
                }
            ]
        )


def test_duplicate_live_generation_upserts_one_deterministic_identity(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'generation.db'}"
    migrate_database(url)
    database = Database(url)

    first = get_predictions(database=database, bundle=Bundle(), pipeline=Pipeline())
    second = get_predictions(database=database, bundle=Bundle(), pipeline=Pipeline())

    assert first == second
    with database.engine.connect() as connection:
        rows = (
            connection.execute(
                text("SELECT run_kind, run_id, COUNT(*) AS count FROM predictions_log")
            )
            .mappings()
            .one()
        )
    assert dict(rows) == {"run_kind": "live", "run_id": "test-model:1.0", "count": 1}


def test_generation_rerun_does_not_erase_recorded_result(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'evaluated-generation.db'}"
    migrate_database(url)
    database = Database(url)
    get_predictions(database=database, bundle=Bundle(), pipeline=Pipeline())
    database.update_predictions_for_match(501, "HOME_TEAM")

    get_predictions(database=database, bundle=Bundle(), pipeline=Pipeline())

    with database.engine.connect() as connection:
        row = connection.execute(
            text("SELECT actual_winner, correct FROM predictions_log WHERE match_id = 501")
        ).one()
    assert tuple(row) == ("HOME_TEAM", True)


def test_preview_generation_returns_predictions_without_writing(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'preview-generation.db'}"
    migrate_database(url)
    database = Database(url)

    predictions = get_predictions(
        database=database,
        bundle=Bundle(),
        pipeline=Pipeline(),
        persist=False,
        max_matches=1,
    )

    assert len(predictions) == 1
    with database.engine.connect() as connection:
        assert connection.execute(text("SELECT COUNT(*) FROM predictions_log")).scalar_one() == 0
