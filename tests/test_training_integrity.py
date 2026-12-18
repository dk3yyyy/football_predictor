from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline

import models.train as train_module
from models.predict import get_predictions
from models.train import GOAL_FEATURES, LABEL_MAP, MODEL_FEATURES, load_model_bundle


@dataclass(frozen=True)
class GoalFitObservation:
    kind: str
    row_ids: tuple[int, ...]
    targets: tuple[float, ...]


class UnseenRowRegressor(LinearRegression):
    """Expose in-sample stacking by returning distinct values for unseen row identities."""

    instances: ClassVar[list[UnseenRowRegressor]] = []
    fit_observations: ClassVar[list[GoalFitObservation]] = []

    def fit(self, X, y, sample_weight=None):
        features = np.asarray(X, dtype=float)
        targets = np.asarray(y, dtype=float)
        row_ids = features[:, 0].astype(int)
        expected_home = row_ids % 3
        self.kind_ = "home" if np.array_equal(targets, expected_home) else "away"
        self.targets_by_row_id_ = dict(zip(row_ids.tolist(), targets.tolist(), strict=True))
        self.predict_row_ids_: list[tuple[int, ...]] = []
        type(self).instances.append(self)
        type(self).fit_observations.append(
            GoalFitObservation(self.kind_, tuple(row_ids), tuple(targets))
        )
        return super().fit(features, targets, sample_weight=sample_weight)

    def predict(self, X):
        row_ids = np.asarray(X, dtype=float)[:, 0].astype(int)
        self.predict_row_ids_.append(tuple(row_ids))
        unseen_offset = 10_000 if self.kind_ == "home" else 20_000
        return np.asarray(
            [self.targets_by_row_id_.get(row_id, unseen_offset + row_id) for row_id in row_ids],
            dtype=float,
        )


class ObservedClassifier(LogisticRegression):
    fit_inputs: ClassVar[list[np.ndarray]] = []
    fit_targets: ClassVar[list[np.ndarray]] = []

    def fit(self, X, y, sample_weight=None):
        type(self).fit_inputs.append(np.asarray(X, dtype=float).copy())
        type(self).fit_targets.append(np.asarray(y, dtype=int).copy())
        return super().fit(X, y, sample_weight=sample_weight)


class SyntheticTrainingPipeline:
    def __init__(self, frame: pd.DataFrame):
        self.frame = frame

    def build_dataset(self) -> pd.DataFrame:
        return self.frame.copy()


class SyntheticServingPipeline:
    def build_fixtures_predict_set(self, max_matches: int = 1) -> pd.DataFrame:
        frame = _keyed_training_frame(1)
        for offset, feature in enumerate(MODEL_FEATURES):
            frame[feature] = 500.0 + offset / 100.0
        frame["match_id"] = 999
        frame["source"] = "synthetic"
        frame["home_team_name"] = "Future Home"
        frame["away_team_name"] = "Future Away"
        frame["utc_date"] = pd.Timestamp("2027-01-01", tz="UTC")
        frame["feature_data_cutoff"] = pd.Timestamp("2026-07-01", tz="UTC")
        frame["league_key"] = "synthetic"
        return frame.head(max_matches)


def _keyed_training_frame(size: int = 120) -> pd.DataFrame:
    row_ids = np.arange(size)
    frame = pd.DataFrame(
        {
            "row_key": [f"synthetic:{row_id:03d}" for row_id in row_ids],
            "utc_date": pd.date_range("2024-01-01", periods=size, freq="D", tz="UTC"),
            "winner": np.asarray(["AWAY_TEAM", "DRAW", "HOME_TEAM"])[row_ids % 3],
            "home_goals_ft": (row_ids % 3).astype(float),
            "away_goals_ft": (2 - row_ids % 3).astype(float),
        }
    )
    for offset, feature in enumerate(MODEL_FEATURES):
        frame[feature] = row_ids.astype(float) + offset / 100.0
    return frame


def _reset_observations() -> None:
    UnseenRowRegressor.instances.clear()
    UnseenRowRegressor.fit_observations.clear()
    ObservedClassifier.fit_inputs.clear()
    ObservedClassifier.fit_targets.clear()


def _install_observed_estimators(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        train_module,
        "_goal_estimator",
        lambda: Pipeline(
            [("imputer", SimpleImputer(strategy="median")), ("model", UnseenRowRegressor())]
        ),
    )
    monkeypatch.setattr(
        train_module,
        "_classifier",
        lambda: Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", ObservedClassifier(random_state=42, max_iter=2_000)),
            ]
        ),
    )


def _canonical_bundle_hash(bundle) -> str:
    return joblib.hash(
        (
            bundle.outcome_model,
            bundle.home_goal_model,
            bundle.away_goal_model,
            bundle.feature_names,
            bundle.outcome_feature_names,
        )
    )


def _assert_observed_temporal_training(frame: pd.DataFrame) -> None:
    # Five OOF folds fit two goal models each, followed by two train-prefix refits.
    assert len(UnseenRowRegressor.instances) == 12
    oof_instances = UnseenRowRegressor.instances[:-2]
    final_instances = UnseenRowRegressor.instances[-2:]
    assert [instance.kind_ for instance in final_instances] == ["home", "away"]

    for home_model, away_model in zip(oof_instances[::2], oof_instances[1::2], strict=True):
        assert home_model.kind_ == "home"
        assert away_model.kind_ == "away"
        assert len(home_model.predict_row_ids_) == len(away_model.predict_row_ids_) == 1
        assert home_model.predict_row_ids_[0] == away_model.predict_row_ids_[0]
        assert max(home_model.targets_by_row_id_) < min(home_model.predict_row_ids_[0])
        assert max(away_model.targets_by_row_id_) < min(away_model.predict_row_ids_[0])

    expected_train_ids = set(range(84))
    for observation in UnseenRowRegressor.fit_observations:
        assert set(observation.row_ids).issubset(expected_train_ids)
        expected_targets = frame.iloc[list(observation.row_ids)][
            "home_goals_ft" if observation.kind == "home" else "away_goals_ft"
        ].to_numpy()
        np.testing.assert_array_equal(observation.targets, expected_targets)

    assert len(ObservedClassifier.fit_inputs) == len(ObservedClassifier.fit_targets) == 1
    classifier_input = ObservedClassifier.fit_inputs[0]
    classifier_targets = ObservedClassifier.fit_targets[0]
    classifier_row_ids = classifier_input[:, 0].astype(int)
    assert classifier_row_ids.tolist() == list(range(28, 84))
    assert set(classifier_row_ids).isdisjoint(range(84, 120))
    np.testing.assert_array_equal(
        classifier_targets,
        frame.iloc[classifier_row_ids]["winner"].map(LABEL_MAP).to_numpy(),
    )

    # These values are emitted only for rows absent from each goal model's fit set. If
    # train_outcome_model substitutes in-sample goal predictions, these assertions fail.
    goal_columns = classifier_input[:, -len(GOAL_FEATURES) :]
    np.testing.assert_array_equal(goal_columns[:, 0], 10_000 + classifier_row_ids)
    np.testing.assert_array_equal(goal_columns[:, 1], 20_000 + classifier_row_ids)
    np.testing.assert_array_equal(goal_columns[:, 2], np.full(len(classifier_row_ids), -10_000))
    assert not np.array_equal(goal_columns[:, 0], frame.iloc[classifier_row_ids]["home_goals_ft"])
    assert not np.array_equal(goal_columns[:, 1], frame.iloc[classifier_row_ids]["away_goals_ft"])


@pytest.mark.filterwarnings(
    "ignore:Setting the shape on a NumPy array has been deprecated:DeprecationWarning"
)
def test_training_observations_prove_oof_integrity_determinism_and_serving_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = _keyed_training_frame()
    _install_observed_estimators(monkeypatch)

    _reset_observations()
    first_path = tmp_path / "first.joblib"
    first = train_module.train_outcome_model(
        artifact_path=first_path,
        holdout_contract_path=tmp_path / "first.holdout.json",
        evaluation_version="determinism-v1",
        pipeline=SyntheticTrainingPipeline(frame),
    )
    assert first is not None
    _assert_observed_temporal_training(frame)
    first_fit_observations = list(UnseenRowRegressor.fit_observations)
    first_classifier_input = ObservedClassifier.fit_inputs[0].copy()
    first_classifier_targets = ObservedClassifier.fit_targets[0].copy()
    first_loaded = load_model_bundle(first_path)
    first_prediction = get_predictions(
        bundle=first_loaded,
        pipeline=SyntheticServingPipeline(),
        persist=False,
        max_matches=1,
    )
    first_hash = _canonical_bundle_hash(first_loaded)

    assert first_loaded.feature_names == MODEL_FEATURES
    assert first_loaded.outcome_feature_names == MODEL_FEATURES + GOAL_FEATURES
    assert len(first_prediction) == 1
    assert sum(
        first_prediction[0][name] for name in ("pred_away_win", "pred_draw", "pred_home_win")
    ) == pytest.approx(1.0)

    _reset_observations()
    second_path = tmp_path / "second.joblib"
    shuffled = frame.sample(frac=1, random_state=91).reset_index(drop=True)
    second = train_module.train_outcome_model(
        artifact_path=second_path,
        holdout_contract_path=tmp_path / "second.holdout.json",
        evaluation_version="determinism-v1",
        pipeline=SyntheticTrainingPipeline(shuffled),
    )
    assert second is not None
    _assert_observed_temporal_training(frame)
    second_loaded = load_model_bundle(second_path)
    second_prediction = get_predictions(
        bundle=second_loaded,
        pipeline=SyntheticServingPipeline(),
        persist=False,
        max_matches=1,
    )

    assert UnseenRowRegressor.fit_observations == first_fit_observations
    np.testing.assert_array_equal(ObservedClassifier.fit_inputs[0], first_classifier_input)
    np.testing.assert_array_equal(ObservedClassifier.fit_targets[0], first_classifier_targets)
    assert second.metadata["oof_folds"] == first.metadata["oof_folds"]
    assert second.metadata["metrics"] == first.metadata["metrics"]
    assert _canonical_bundle_hash(second_loaded) == first_hash
    for field in (
        "pred_away_win",
        "pred_draw",
        "pred_home_win",
        "pred_home_goals",
        "pred_away_goals",
    ):
        assert second_prediction[0][field] == pytest.approx(first_prediction[0][field])


@pytest.mark.filterwarnings(
    "ignore:Setting the shape on a NumPy array has been deprecated:DeprecationWarning"
)
def test_future_label_mutation_cannot_change_any_base_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = _keyed_training_frame()
    _install_observed_estimators(monkeypatch)

    _reset_observations()
    baseline = train_module.train_outcome_model(
        artifact_path=tmp_path / "baseline.joblib",
        holdout_contract_path=tmp_path / "baseline.holdout.json",
        evaluation_version="future-label-v1",
        pipeline=SyntheticTrainingPipeline(frame),
    )
    assert baseline is not None
    baseline_goal_fits = list(UnseenRowRegressor.fit_observations)
    baseline_classifier_input = ObservedClassifier.fit_inputs[0].copy()
    baseline_classifier_targets = ObservedClassifier.fit_targets[0].copy()

    changed = frame.copy()
    changed.loc[84:, "winner"] = changed.loc[84:, "winner"].map(
        {"AWAY_TEAM": "DRAW", "DRAW": "HOME_TEAM", "HOME_TEAM": "AWAY_TEAM"}
    )
    _reset_observations()
    mutated = train_module.train_outcome_model(
        artifact_path=tmp_path / "mutated.joblib",
        holdout_contract_path=tmp_path / "mutated.holdout.json",
        evaluation_version="future-label-v1",
        pipeline=SyntheticTrainingPipeline(changed),
    )
    assert mutated is not None

    assert UnseenRowRegressor.fit_observations == baseline_goal_fits
    np.testing.assert_array_equal(ObservedClassifier.fit_inputs[0], baseline_classifier_input)
    np.testing.assert_array_equal(ObservedClassifier.fit_targets[0], baseline_classifier_targets)


@pytest.mark.filterwarnings("ignore:.*found in sys.modules after import of package:RuntimeWarning")
def test_cli_entry_point_delegates_to_the_importable_module(monkeypatch) -> None:
    """`python -m models.train` must not pickle classes under `__main__`."""
    import runpy
    import sys

    import models.train as canonical

    calls: list[str] = []

    def fake_main() -> int:
        calls.append(canonical.ModelBundle.__module__)
        return 0

    monkeypatch.setattr(canonical, "main", fake_main)
    monkeypatch.setitem(sys.modules, "models.train", canonical)
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("models.train", run_name="__main__")

    assert exit_info.value.code == 0
    assert calls == ["models.train"]


def test_legacy_main_pickled_bundle_fails_closed_with_retrain_message(tmp_path) -> None:
    """Bundles saved by the old CLI reference `__main__.ModelBundle`; loading must not crash."""
    import hashlib
    import sys

    from models.train import load_model_bundle

    class LegacyModelBundle:
        pass

    main_module = sys.modules["__main__"]
    LegacyModelBundle.__module__ = "__main__"
    LegacyModelBundle.__qualname__ = "LegacyModelBundle"
    setattr(main_module, "LegacyModelBundle", LegacyModelBundle)
    artifact = tmp_path / "model_bundle.joblib"
    try:
        joblib.dump(LegacyModelBundle(), artifact)
    finally:
        delattr(main_module, "LegacyModelBundle")
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    artifact.with_suffix(".sha256").write_text(f"{digest}  {artifact.name}\n")

    with pytest.raises(ValueError, match="retrain it with `python -m models.train`"):
        load_model_bundle(artifact)
