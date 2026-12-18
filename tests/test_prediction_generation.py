from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

import predict_advanced
import predict_real
from db.database import Database
from db.migrations import migrate_database
from models.predict import get_predictions
from models.train import blend_outcome_probabilities, poisson_outcome_probabilities

# Live rows require created_at (wall clock) strictly before kickoff, so fixture kickoffs are
# anchored to today instead of a calendar date that eventually slips into the past.
FUTURE_KICKOFF = pd.Timestamp.now(tz="UTC").floor("D") + pd.Timedelta(days=60, hours=15)


class GoalModel:
    def __init__(self, value: float):
        self.value = value

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.full(len(frame), self.value)


class OutcomeModel:
    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return np.tile(np.array([0.2, 0.3, 0.5]), (len(frame), 1))


class MalformedOutcomeModel:
    def __init__(self, probabilities: Any):
        self.probabilities = probabilities

    def predict_proba(self, _frame: pd.DataFrame) -> Any:
        return self.probabilities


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
        "schema_version": "3",
        "build_id": "a" * 64,
        "probability_ensemble": {
            "strategy": "fixed-linear-blend",
            "classifier_weight": 1.0,
            "poisson_weight": 0.0,
            "poisson_max_goals": 10,
        },
    }

    def validate_base_features(self, frame: pd.DataFrame) -> None:
        assert list(frame.columns) == self.feature_names


class Pipeline:
    def build_fixtures_predict_set(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "match_id": 501,
                    "source": "fixture",
                    "home_team_name": "Home",
                    "away_team_name": "Away",
                    "utc_date": FUTURE_KICKOFF,
                    "feature_data_cutoff": pd.Timestamp("2026-07-01T15:00:00Z"),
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
    assert dict(rows) == {
        "run_kind": "live",
        "run_id": "test-model:1.0:aaaaaaaaaaaa",
        "count": 1,
    }


def test_generation_rerun_does_not_erase_recorded_result(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'evaluated-generation.db'}"
    migrate_database(url)
    database = Database(url)
    get_predictions(database=database, bundle=Bundle(), pipeline=Pipeline())
    database.update_predictions_for_match("fixture", 501, "HOME_TEAM")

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


def test_generation_serves_the_persisted_classifier_poisson_blend() -> None:
    bundle = Bundle()
    bundle.metadata = {
        **Bundle.metadata,
        "probability_ensemble": {
            "strategy": "fixed-linear-blend",
            "classifier_weight": 0.5,
            "poisson_weight": 0.5,
            "poisson_max_goals": 10,
        },
    }

    predictions = get_predictions(bundle=bundle, pipeline=Pipeline(), persist=False)

    score_probabilities = poisson_outcome_probabilities(np.array([1.5]), np.array([0.8]))
    expected = blend_outcome_probabilities(
        np.array([[0.2, 0.3, 0.5]]), score_probabilities, poisson_weight=0.5
    )[0]
    assert predictions[0]["pred_away_win"] == pytest.approx(expected[0])
    assert predictions[0]["pred_draw"] == pytest.approx(expected[1])
    assert predictions[0]["pred_home_win"] == pytest.approx(expected[2])


@pytest.mark.parametrize("persist", [False, True])
@pytest.mark.parametrize(
    "probabilities",
    [
        np.array([0.2, 0.3, 0.5]),
        np.array([[0.2, 0.8]]),
        np.array([[0.2, 0.3, 0.4, 0.1]]),
        np.array([[np.nan, 0.4, 0.6]]),
        np.array([[np.inf, 0.0, 0.0]]),
        np.array([[-0.1, 0.5, 0.6]]),
        np.array([[0.8, 0.8, -0.6]]),
        np.array([[0.2, 0.2, 0.2]]),
    ],
)
def test_generation_rejects_malformed_probability_matrix_before_payload_or_write(
    tmp_path: Path, persist: bool, probabilities: Any
) -> None:
    url = f"sqlite:///{tmp_path / f'malformed-{persist}.db'}"
    migrate_database(url)
    database = Database(url)
    bundle = Bundle()
    setattr(bundle, "outcome_model", MalformedOutcomeModel(probabilities))

    with pytest.raises(ValueError, match="probabilit"):
        get_predictions(
            database=database,
            bundle=bundle,
            pipeline=Pipeline(),
            persist=persist,
        )

    with database.engine.connect() as connection:
        assert connection.execute(text("SELECT COUNT(*) FROM predictions_log")).scalar_one() == 0


def test_generation_retains_valid_probability_ties_for_explicit_downstream_abstention() -> None:
    bundle = Bundle()
    setattr(bundle, "outcome_model", MalformedOutcomeModel(np.array([[0.4, 0.4, 0.2]])))

    predictions = get_predictions(bundle=bundle, pipeline=Pipeline(), persist=False)

    assert predictions[0]["pred_away_win"] == pytest.approx(0.4)
    assert predictions[0]["pred_draw"] == pytest.approx(0.4)
    assert predictions[0]["confidence"] == pytest.approx(0.4)


def test_batch_compatibility_entrypoint_filters_a_read_only_preview(monkeypatch) -> None:
    calls: list[dict[str, bool]] = []

    def fake_predictions(**kwargs):
        calls.append(kwargs)
        return [
            {"home_team": "Requested Home", "away_team": "Requested Away"},
            {"home_team": "Other Home", "away_team": "Other Away"},
        ]

    monkeypatch.setattr(predict_advanced, "get_predictions", fake_predictions)

    result = predict_advanced.predict_custom_batch([("requested home", "requested away")])

    assert result == [{"home_team": "Requested Home", "away_team": "Requested Away"}]
    assert calls == [{"persist": False}]


def test_single_match_compatibility_entrypoint_searches_a_read_only_preview(monkeypatch) -> None:
    calls: list[dict[str, bool]] = []

    def fake_predictions(**kwargs):
        calls.append(kwargs)
        return [
            {"home_team": "Requested Home", "away_team": "Requested Away"},
            {"home_team": "Other Home", "away_team": "Other Away"},
        ]

    monkeypatch.setattr(predict_real, "get_predictions", fake_predictions)

    result = predict_real.predict_real_match("requested", "away")

    assert result == {"home_team": "Requested Home", "away_team": "Requested Away"}
    assert calls == [{"persist": False}]
