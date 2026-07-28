from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline

import models.train as train_module
from models.predict import get_predictions
from models.train import (
    MODEL_FEATURES,
    MODEL_SCHEMA_VERSION,
    ModelBundle,
    blend_outcome_probabilities,
    calibrate_prefit,
    chronological_split,
    compute_classification_metrics,
    freeze_chronological_split,
    generate_goal_oof_predictions,
    load_model_bundle,
    poisson_outcome_probabilities,
    save_model_bundle,
    verify_model_bundle_checksum,
)


class RecordingLinearRegression(LinearRegression):
    fit_inputs: list[np.ndarray] = []
    predict_inputs: list[np.ndarray] = []

    def fit(self, X, y, sample_weight=None):
        self.observed_fit_input_ = np.asarray(X).copy()
        self.observed_predict_inputs_: list[np.ndarray] = []
        type(self).fit_inputs.append(self.observed_fit_input_)
        return super().fit(X, y, sample_weight=sample_weight)

    def predict(self, X):
        observed = np.asarray(X).copy()
        self.observed_predict_inputs_.append(observed)
        type(self).predict_inputs.append(observed)
        return super().predict(X)


class RecordingLogisticRegression(LogisticRegression):
    fit_inputs: list[np.ndarray] = []
    fit_targets: list[np.ndarray] = []

    def fit(self, X, y, sample_weight=None):
        type(self).fit_inputs.append(np.asarray(X).copy())
        type(self).fit_targets.append(np.asarray(y).copy())
        return super().fit(X, y, sample_weight=sample_weight)


def _provenance_build_id(metadata: dict[str, object]) -> str:
    build_keys = (
        "schema_version",
        "model_name",
        "model_version",
        "trainer_version",
        "training_cutoff",
        "code_revision",
        "source_tree_hash",
        "feature_names",
        "outcome_feature_names",
        "estimator_parameters",
        "data_coverage",
        "frozen_manifest_hash",
        "runtime",
        "fitted_components",
        "fitted_state_hash",
        "probability_ensemble",
        "data_kind",
        "seed",
    )
    return hashlib.sha256(
        json.dumps(
            {key: metadata[key] for key in build_keys},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def _valid_provenance(
    fitted_models: tuple[object, object, object] | None = None,
) -> dict[str, object]:
    fitted_models = fitted_models or ({}, {}, {})
    outcome_features = MODEL_FEATURES + [
        "predicted_home_goals",
        "predicted_away_goals",
        "predicted_goal_diff",
    ]
    metadata: dict[str, object] = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "model_name": "temporal-stacked-xgboost",
        "model_version": "3.1.0",
        "trainer_version": "3.1.0",
        "training_cutoff": "2024-01-31T00:00:00+00:00",
        "code_revision": "unavailable",
        "source_tree_hash": "b" * 64,
        "feature_names": MODEL_FEATURES,
        "outcome_feature_names": outcome_features,
        "estimator_parameters": {
            "goal_model": [{"name": "seed", "value": 42}],
            "outcome_model": [{"name": "seed", "value": 42}],
            "calibration": [{"name": "method", "value": "sigmoid"}],
        },
        "data_coverage": {
            "sources": ["unavailable"],
            "competitions": ["unavailable"],
            "seasons": ["unavailable"],
            "start": "2024-01-01T00:00:00+00:00",
            "end": "2024-01-31T00:00:00+00:00",
        },
        "frozen_manifest_hash": "c" * 64,
        "runtime": {
            "joblib": "1.5.0",
            "numpy": "2.3.0",
            "pandas": "2.3.0",
            "python": "3.14.0",
            "scikit_learn": "1.7.0",
            "xgboost": "3.0.0",
        },
        "fitted_components": {
            "away_goal_model": "sklearn.pipeline.Pipeline",
            "home_goal_model": "sklearn.pipeline.Pipeline",
            "outcome_base_model": "sklearn.pipeline.Pipeline",
            "outcome_model": "sklearn.calibration.CalibratedClassifierCV",
        },
        "fitted_state_hash": train_module._fitted_state_hash(*fitted_models),
        "probability_ensemble": {
            "strategy": "fixed-linear-blend",
            "classifier_weight": 0.5,
            "poisson_weight": 0.5,
            "poisson_max_goals": 10,
        },
        "data_kind": "historical",
        "seed": 42,
    }
    metadata["build_id"] = _provenance_build_id(metadata)
    return metadata


def _timeline(size: int = 30) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "row_key": [f"test:{index}" for index in range(size)],
            "utc_date": pd.date_range("2024-01-01", periods=size, freq="D", tz="UTC"),
            "value": np.arange(size, dtype=float),
        }
    )


def _training_frame(size: int = 90) -> pd.DataFrame:
    index = np.arange(size, dtype=float)
    frame = pd.DataFrame(
        {
            "row_key": [f"synthetic:{position}" for position in range(size)],
            "utc_date": pd.date_range("2024-01-01", periods=size, freq="D", tz="UTC"),
            "winner": np.array(["AWAY_TEAM", "DRAW", "HOME_TEAM"])[np.arange(size) % 3],
            "home_goals_ft": np.array([0.0, 1.0, 2.0])[np.arange(size) % 3],
            "away_goals_ft": np.array([2.0, 1.0, 0.0])[np.arange(size) % 3],
        }
    )
    for offset, feature in enumerate(MODEL_FEATURES):
        frame[feature] = index + offset / 100.0
    return frame


def test_chronological_split_is_strict_disjoint_and_holdout_hash_is_stable() -> None:
    frame = _timeline().sample(frac=1, random_state=9)

    split = chronological_split(frame, train_fraction=0.6, calibration_fraction=0.2)

    assert set(split.train["row_key"]).isdisjoint(split.calibration["row_key"])
    assert set(split.train["row_key"]).isdisjoint(split.test["row_key"])
    assert set(split.calibration["row_key"]).isdisjoint(split.test["row_key"])
    assert split.train["utc_date"].max() < split.calibration["utc_date"].min()
    assert split.calibration["utc_date"].max() < split.test["utc_date"].min()
    repeated = chronological_split(frame.iloc[::-1], train_fraction=0.6, calibration_fraction=0.2)
    assert split.holdout_hash == repeated.holdout_hash


def test_frozen_split_reuses_exact_manifest_when_future_rows_are_appended(tmp_path: Path) -> None:
    frame = _timeline()
    contract_path = tmp_path / "holdout.json"
    original = freeze_chronological_split(
        frame,
        contract_path=contract_path,
        evaluation_version="evaluation-v1",
        train_fraction=0.6,
        calibration_fraction=0.2,
    )
    appended = pd.concat(
        [
            frame,
            pd.DataFrame(
                {
                    "row_key": ["test:future"],
                    "utc_date": [pd.Timestamp("2025-01-01", tz="UTC")],
                    "value": [999.0],
                }
            ),
        ],
        ignore_index=True,
    )

    repeated = freeze_chronological_split(
        appended.sample(frac=1, random_state=11),
        contract_path=contract_path,
        evaluation_version="evaluation-v1",
        train_fraction=0.6,
        calibration_fraction=0.2,
    )

    assert repeated.train["row_key"].tolist() == original.train["row_key"].tolist()
    assert repeated.calibration["row_key"].tolist() == original.calibration["row_key"].tolist()
    assert repeated.test["row_key"].tolist() == original.test["row_key"].tolist()
    assert repeated.holdout_hash == original.holdout_hash


def test_frozen_split_fails_closed_for_historical_or_holdout_mutation(tmp_path: Path) -> None:
    frame = _timeline()
    contract_path = tmp_path / "holdout.json"
    split = freeze_chronological_split(
        frame,
        contract_path=contract_path,
        evaluation_version="evaluation-v1",
    )

    changed_holdout = frame.copy()
    changed_holdout.loc[changed_holdout["row_key"].eq(split.test.iloc[0]["row_key"]), "value"] = -1
    with pytest.raises(ValueError, match="frozen holdout content"):
        freeze_chronological_split(
            changed_holdout,
            contract_path=contract_path,
            evaluation_version="evaluation-v1",
        )

    inserted_history = pd.concat(
        [
            frame,
            pd.DataFrame(
                {
                    "row_key": ["test:inserted"],
                    "utc_date": [frame.iloc[5]["utc_date"] + pd.Timedelta(hours=1)],
                    "value": [5.5],
                }
            ),
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="historical rows outside its manifest"):
        freeze_chronological_split(
            inserted_history,
            contract_path=contract_path,
            evaluation_version="evaluation-v1",
        )


def test_frozen_split_requires_explicit_evaluation_rotation(tmp_path: Path) -> None:
    contract_path = tmp_path / "holdout.json"
    freeze_chronological_split(
        _timeline(), contract_path=contract_path, evaluation_version="evaluation-v1"
    )

    with pytest.raises(ValueError, match="evaluation version"):
        freeze_chronological_split(
            _timeline(36), contract_path=contract_path, evaluation_version="evaluation-v2"
        )

    with pytest.raises(ValueError, match="new evaluation version"):
        freeze_chronological_split(
            _timeline(36),
            contract_path=contract_path,
            evaluation_version="evaluation-v1",
            allow_new_evaluation=True,
        )

    rotated = freeze_chronological_split(
        _timeline(36),
        contract_path=contract_path,
        evaluation_version="evaluation-v2",
        allow_new_evaluation=True,
    )

    assert rotated.test["row_key"].iloc[-1] == "test:35"


@pytest.mark.parametrize("evaluation_version", ["", "bad version!", "v" * 21])
def test_frozen_split_rejects_evaluation_versions_that_cannot_be_persisted(
    tmp_path: Path, evaluation_version: str
) -> None:
    with pytest.raises(ValueError, match="persistable model identity"):
        freeze_chronological_split(
            _timeline(),
            contract_path=tmp_path / "holdout.json",
            evaluation_version=evaluation_version,
        )


def test_goal_oof_predictions_record_strict_temporal_provenance() -> None:
    frame = _timeline(24)
    X = frame[["value"]]
    y_home = frame["value"] * 0.1 + 1
    y_away = frame["value"] * 0.05

    oof, folds = generate_goal_oof_predictions(
        X,
        y_home,
        y_away,
        frame["utc_date"],
        frame["row_key"],
        estimator_factory=LinearRegression,
        n_splits=4,
        min_train_rows=8,
    )

    assert not oof.empty
    assert oof["row_key"].is_unique
    assert np.isfinite(oof[["predicted_home_goals", "predicted_away_goals"]]).all().all()
    assert (oof["max_train_time"] < oof["prediction_time"]).all()
    assert all(fold["max_train_time"] < fold["min_validation_time"] for fold in folds)


def test_goal_oof_estimators_fit_only_strictly_earlier_rows() -> None:
    frame = _timeline(24)
    instances: list[RecordingLinearRegression] = []

    def estimator_factory() -> RecordingLinearRegression:
        estimator = RecordingLinearRegression()
        instances.append(estimator)
        return estimator

    generate_goal_oof_predictions(
        frame[["value"]],
        frame["value"] * 0.1 + 1,
        frame["value"] * 0.05,
        frame["utc_date"],
        frame["row_key"],
        estimator_factory=estimator_factory,
        n_splits=4,
        min_train_rows=8,
    )

    assert instances
    for estimator in instances:
        assert estimator.observed_predict_inputs_
        assert (
            estimator.observed_fit_input_[:, 0].max()
            < estimator.observed_predict_inputs_[0][:, 0].min()
        )


def test_calibration_does_not_refit_the_base_classifier() -> None:
    X_train = np.arange(90, dtype=float).reshape(30, 3)
    y_train = np.array([0, 1, 2] * 10)
    X_cal = np.arange(90, 180, dtype=float).reshape(30, 3)
    y_cal = np.array([0, 1, 2] * 10)
    RecordingLogisticRegression.fit_inputs.clear()
    RecordingLogisticRegression.fit_targets.clear()
    classifier = RecordingLogisticRegression(random_state=42, max_iter=500).fit(X_train, y_train)
    coefficients = classifier.coef_.copy()

    calibrated = calibrate_prefit(classifier, X_cal, y_cal)

    assert len(RecordingLogisticRegression.fit_inputs) == 1
    np.testing.assert_array_equal(RecordingLogisticRegression.fit_inputs[0], X_train)
    np.testing.assert_array_equal(RecordingLogisticRegression.fit_targets[0], y_train)
    np.testing.assert_array_equal(classifier.coef_, coefficients)
    assert calibrated.predict_proba(X_cal).shape == (30, 3)


def test_poisson_outcome_probabilities_are_ordered_normalized_and_symmetric() -> None:
    probabilities = poisson_outcome_probabilities(
        np.array([1.4, 2.0]),
        np.array([1.4, 0.7]),
    )

    assert probabilities.shape == (2, 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), np.ones(2))
    assert probabilities[0, 0] == pytest.approx(probabilities[0, 2])
    assert probabilities[1, 2] > probabilities[1, 0]


def test_probability_blend_uses_persistable_fixed_weight_and_validates_shapes() -> None:
    classifier = np.array([[0.2, 0.3, 0.5]])
    score_model = np.array([[0.4, 0.2, 0.4]])

    blended = blend_outcome_probabilities(classifier, score_model, poisson_weight=0.5)

    np.testing.assert_allclose(blended, np.array([[0.3, 0.25, 0.45]]))
    with pytest.raises(ValueError, match="between 0 and 1"):
        blend_outcome_probabilities(classifier, score_model, poisson_weight=1.1)
    with pytest.raises(ValueError, match="matching N x 3"):
        blend_outcome_probabilities(classifier, np.array([[0.5, 0.5]]))


def test_metrics_include_proper_scores_calibration_and_train_only_baselines() -> None:
    y_train = np.array([2, 2, 2, 1, 0])
    y_test = np.array([0, 1, 2])
    probabilities = np.array([[0.8, 0.1, 0.1], [0.1, 0.7, 0.2], [0.1, 0.2, 0.7]], dtype=float)

    metrics = compute_classification_metrics(y_train, y_test, probabilities, n_bins=3)

    assert metrics["accuracy"] == 1.0
    assert metrics["multiclass_brier"] == pytest.approx(0.1133333333)
    assert metrics["majority_class"] == 2
    assert metrics["majority_accuracy"] == pytest.approx(1 / 3)
    assert metrics["sample_count"] == 3
    assert set(metrics["calibration"]["classwise_ece"]) == {"AWAY", "DRAW", "HOME"}

    expected_log_loss = -float(np.log(probabilities[np.arange(len(y_test)), y_test]).mean())
    priors = np.bincount(y_train, minlength=3) / len(y_train)
    prior_probabilities = np.tile(priors, (len(y_test), 1))
    truth = np.eye(3)[y_test]
    expected_brier = float(np.square(probabilities - truth).sum(axis=1).mean())
    expected_prior_log_loss = -float(np.log(priors[y_test]).mean())
    expected_prior_brier = float(np.square(prior_probabilities - truth).sum(axis=1).mean())
    expected_ece: dict[str, float] = {}
    edges = np.linspace(0.0, 1.0, 4)
    for class_id, class_name in enumerate(["AWAY", "DRAW", "HOME"]):
        class_truth = (y_test == class_id).astype(float)
        confidence = probabilities[:, class_id]
        total = 0.0
        for lower, upper in zip(edges[:-1], edges[1:], strict=True):
            members = (confidence >= lower) & (
                (confidence <= upper) if upper == 1.0 else (confidence < upper)
            )
            if members.any():
                total += float(members.mean()) * abs(
                    float(class_truth[members].mean() - confidence[members].mean())
                )
        expected_ece[class_name] = total

    assert metrics["log_loss"] == pytest.approx(expected_log_loss)
    assert metrics["multiclass_brier"] == pytest.approx(expected_brier)
    assert metrics["prior_log_loss"] == pytest.approx(expected_prior_log_loss)
    assert metrics["prior_multiclass_brier"] == pytest.approx(expected_prior_brier)
    assert metrics["calibration"]["classwise_ece"] == pytest.approx(expected_ece)
    assert metrics["calibration"]["maximum_ece"] == pytest.approx(max(expected_ece.values()))


def test_metrics_abstain_on_probability_ties_instead_of_using_label_order() -> None:
    metrics = compute_classification_metrics(
        np.array([0, 1, 2]),
        np.array([0, 2]),
        np.array([[0.4, 0.4, 0.2], [0.1, 0.2, 0.7]], dtype=float),
    )

    assert metrics["abstention_count"] == 1
    assert metrics["accuracy_sample_count"] == 1
    assert metrics["accuracy_coverage"] == pytest.approx(0.5)
    assert metrics["accuracy"] == 1.0
    assert metrics["majority_accuracy_sample_count"] == 1
    assert metrics["majority_accuracy"] == 0.0


def test_metric_arithmetic_honors_bin_edges_and_fixed_classes_without_metadata() -> None:
    y_train = np.array([0, 0, 0, 1, 2])
    y_test = np.array([0, 0, 2, 2, 0])
    probabilities = np.array(
        [
            [1.00, 0.00, 0.00],
            [0.50, 0.25, 0.25],
            [0.25, 0.25, 0.50],
            [0.00, 0.25, 0.75],
            [0.25, 0.75, 0.00],
        ],
        dtype=float,
    )
    metrics = compute_classification_metrics(y_train, y_test, probabilities, n_bins=4)

    one_hot = np.zeros_like(probabilities)
    one_hot[np.arange(len(y_test)), y_test] = 1.0
    priors = np.array([3 / 5, 1 / 5, 1 / 5])
    expected_log_loss = (
        -sum(np.log(probabilities[index, label]) for index, label in enumerate(y_test)) / 5
    )
    expected_prior_log_loss = -sum(np.log(priors[label]) for label in y_test) / 5
    expected_brier = np.square(probabilities - one_hot).sum() / 5
    expected_prior_brier = np.square(np.tile(priors, (5, 1)) - one_hot).sum() / 5

    expected_ece: dict[str, float] = {}
    bin_edges = [0.0, 0.25, 0.50, 0.75, 1.0]
    for class_id, class_name in enumerate(["AWAY", "DRAW", "HOME"]):
        confidence = probabilities[:, class_id]
        class_truth = (y_test == class_id).astype(float)
        ece = 0.0
        for bin_index in range(4):
            lower = bin_edges[bin_index]
            upper = bin_edges[bin_index + 1]
            in_bin = (confidence >= lower) & (
                (confidence <= upper) if bin_index == 3 else (confidence < upper)
            )
            if in_bin.any():
                ece += (
                    in_bin.sum()
                    / len(y_test)
                    * abs(
                        class_truth[in_bin].sum() / in_bin.sum()
                        - confidence[in_bin].sum() / in_bin.sum()
                    )
                )
        expected_ece[class_name] = ece

    assert metrics["class_support"] == [3, 0, 2]
    assert metrics["training_class_priors"] == pytest.approx(priors)
    assert metrics["log_loss"] == pytest.approx(expected_log_loss)
    assert metrics["multiclass_brier"] == pytest.approx(expected_brier)
    assert metrics["prior_log_loss"] == pytest.approx(expected_prior_log_loss)
    assert metrics["prior_multiclass_brier"] == pytest.approx(expected_prior_brier)
    assert metrics["calibration"]["bins"] == 4
    assert metrics["calibration"]["classwise_ece"] == pytest.approx(expected_ece)
    assert metrics["calibration"]["maximum_ece"] == pytest.approx(max(expected_ece.values()))


@pytest.mark.parametrize(
    ("y_train", "y_test", "probabilities", "message"),
    [
        (np.array([], dtype=int), np.array([0]), np.array([[1.0, 0.0, 0.0]]), "training labels"),
        (np.array([0, 1, 2]), np.array([], dtype=int), np.empty((0, 3)), "evaluation labels"),
    ],
)
def test_metric_arithmetic_rejects_empty_windows_without_fake_values(
    y_train: np.ndarray,
    y_test: np.ndarray,
    probabilities: np.ndarray,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        compute_classification_metrics(y_train, y_test, probabilities)


@pytest.mark.filterwarnings(
    "ignore:Setting the shape on a NumPy array has been deprecated:DeprecationWarning"
)
def test_train_outcome_model_is_oof_only_deterministic_and_serve_compatible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = _training_frame(120)

    class TrainingPipeline:
        def build_dataset(self) -> pd.DataFrame:
            return frame.copy()

    class FixturePipeline:
        def build_fixtures_predict_set(self, max_matches: int = 1) -> pd.DataFrame:
            fixture = _training_frame(1)
            fixture["match_id"] = 999
            fixture["source"] = "synthetic"
            fixture["home_team_name"] = "Future Home"
            fixture["away_team_name"] = "Future Away"
            fixture["utc_date"] = pd.Timestamp("2026-01-01", tz="UTC")
            fixture["feature_data_cutoff"] = pd.Timestamp("2025-12-01", tz="UTC")
            fixture["league_key"] = "synthetic"
            return fixture.head(max_matches)

    RecordingLinearRegression.fit_inputs.clear()
    RecordingLinearRegression.predict_inputs.clear()
    RecordingLogisticRegression.fit_inputs.clear()
    RecordingLogisticRegression.fit_targets.clear()
    monkeypatch.setattr(
        train_module,
        "_goal_estimator",
        lambda: Pipeline(
            [("imputer", SimpleImputer(strategy="median")), ("model", RecordingLinearRegression())]
        ),
    )
    monkeypatch.setattr(
        train_module,
        "_classifier",
        lambda: Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", RecordingLogisticRegression(random_state=42, max_iter=1000)),
            ]
        ),
    )

    first_artifact = tmp_path / "first.joblib"
    first_contract = tmp_path / "first.holdout.json"
    first = train_module.train_outcome_model(
        artifact_path=first_artifact,
        holdout_contract_path=first_contract,
        evaluation_version="evaluation-v1",
        pipeline=TrainingPipeline(),
    )

    assert first is not None
    assert first_contract.exists()
    loaded = load_model_bundle(first_artifact)
    assert loaded.feature_names == MODEL_FEATURES
    assert loaded.outcome_feature_names == first.outcome_feature_names
    assert len(RecordingLogisticRegression.fit_inputs) == 1
    classifier_row_ids = RecordingLogisticRegression.fit_inputs[0][:, 0]
    assert classifier_row_ids.tolist() == pytest.approx(list(range(28, 84)))
    assert all(
        set(fit[:, 0]).issubset(set(range(84))) for fit in RecordingLinearRegression.fit_inputs
    )

    first_predictions = get_predictions(
        bundle=loaded, pipeline=FixturePipeline(), persist=False, max_matches=1
    )
    assert len(first_predictions) == 1
    assert sum(
        first_predictions[0][name] for name in ("pred_away_win", "pred_draw", "pred_home_win")
    ) == pytest.approx(1.0)

    second_artifact = tmp_path / "second.joblib"
    second = train_module.train_outcome_model(
        artifact_path=second_artifact,
        holdout_contract_path=tmp_path / "second.holdout.json",
        evaluation_version="evaluation-v2",
        pipeline=TrainingPipeline(),
    )
    assert second is not None
    second_predictions = get_predictions(
        bundle=load_model_bundle(second_artifact),
        pipeline=FixturePipeline(),
        persist=False,
        max_matches=1,
    )
    for name in ("pred_away_win", "pred_draw", "pred_home_win"):
        assert second_predictions[0][name] == pytest.approx(first_predictions[0][name])
    assert second.metadata["holdout_row_key_hash"] == first.metadata["holdout_row_key_hash"]
    assert second.metadata["holdout_content_hash"] == first.metadata["holdout_content_hash"]
    assert second.metadata["metrics"] == first.metadata["metrics"]
    assert first.metadata["model_version"] == "evaluation-v1"
    assert second.metadata["model_version"] == "evaluation-v2"
    assert first_predictions[0]["run_id"] != second_predictions[0]["run_id"]
    assert first_predictions[0]["artifact_id"] == first.metadata["build_id"]
    feature_snapshot = json.loads(first_predictions[0]["features_json"])
    assert feature_snapshot["artifact_build_id"] == first.metadata["build_id"]
    assert {
        "build_id",
        "code_revision",
        "estimator_parameters",
        "data_coverage",
        "frozen_manifest_hash",
        "fitted_state_hash",
        "probability_ensemble",
    } <= first.metadata.keys()
    assert len(first.metadata["build_id"]) == 64
    assert first.metadata["frozen_manifest_hash"]
    assert first.metadata["estimator_parameters"]["goal_model"]
    assert first.metadata["estimator_parameters"]["outcome_model"]
    assert set(first.metadata["data_coverage"]) == {
        "sources",
        "competitions",
        "seasons",
        "start",
        "end",
    }


def test_model_bundle_load_rejects_component_state_swap_under_original_identity(
    tmp_path: Path,
) -> None:
    original_models = ({"kind": "outcome"}, {"kind": "home"}, {"kind": "away"})
    metadata = _valid_provenance(original_models)
    bundle = ModelBundle(
        outcome_model=original_models[0],
        home_goal_model=original_models[1],
        away_goal_model=original_models[2],
        feature_names=MODEL_FEATURES,
        outcome_feature_names=cast(list[str], metadata["outcome_feature_names"]),
        metadata=metadata,
    )
    artifact = tmp_path / "original.joblib"
    save_model_bundle(bundle, artifact)
    bundle.home_goal_model = {"kind": "different-fitted-state"}
    save_model_bundle(bundle, artifact)

    with pytest.raises(ValueError, match="fitted state"):
        load_model_bundle(artifact)


def test_model_bundle_round_trip_enforces_schema_and_metadata(tmp_path: Path) -> None:
    original_models = ({"kind": "outcome"}, {"kind": "home"}, {"kind": "away"})
    metadata = _valid_provenance(original_models)
    bundle = ModelBundle(
        outcome_model=original_models[0],
        home_goal_model=original_models[1],
        away_goal_model=original_models[2],
        feature_names=MODEL_FEATURES,
        outcome_feature_names=MODEL_FEATURES
        + [
            "predicted_home_goals",
            "predicted_away_goals",
            "predicted_goal_diff",
        ],
        metadata=metadata,
    )
    artifact = tmp_path / "model_bundle.joblib"

    save_model_bundle(bundle, artifact)
    loaded = load_model_bundle(artifact)

    assert loaded.metadata == metadata
    digest = verify_model_bundle_checksum(artifact)
    assert artifact.with_suffix(".sha256").read_text().split()[0] == digest
    manifest = json.loads(artifact.with_suffix(".manifest.json").read_text())
    assert manifest["artifact_sha256"] == digest
    valid = pd.DataFrame([{name: 1.0 for name in MODEL_FEATURES}], columns=MODEL_FEATURES)
    loaded.validate_base_features(valid)
    with pytest.raises(ValueError, match="ordered feature schema"):
        loaded.validate_base_features(valid[MODEL_FEATURES[::-1]])
    with pytest.raises(ValueError, match="non-finite"):
        invalid = valid.copy()
        invalid.iloc[0, 0] = np.inf
        loaded.validate_base_features(invalid)

    artifact.write_bytes(artifact.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        verify_model_bundle_checksum(artifact)


def test_model_bundle_load_rejects_incomplete_provenance(tmp_path: Path) -> None:
    bundle = ModelBundle(
        outcome_model={},
        home_goal_model={},
        away_goal_model={},
        feature_names=MODEL_FEATURES,
        outcome_feature_names=MODEL_FEATURES,
        metadata={"schema_version": MODEL_SCHEMA_VERSION},
    )
    artifact = tmp_path / "incomplete.joblib"
    save_model_bundle(bundle, artifact)

    with pytest.raises(ValueError, match="provenance"):
        load_model_bundle(artifact)


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("model_name", ""),
        ("code_revision", ""),
        ("training_cutoff", "not-a-timestamp"),
        ("estimator_parameters", "not-ordered-parameters"),
        ("data_coverage", "not-coverage"),
    ],
)
def test_model_bundle_load_rejects_checksum_valid_malformed_provenance(
    tmp_path: Path, field: str, invalid: object
) -> None:
    metadata = _valid_provenance()
    metadata[field] = invalid
    bundle = ModelBundle(
        {},
        {},
        {},
        MODEL_FEATURES,
        cast(list[str], metadata["outcome_feature_names"]),
        metadata,
    )
    artifact = tmp_path / f"malformed-{field}.joblib"
    save_model_bundle(bundle, artifact)

    with pytest.raises(ValueError, match="provenance"):
        load_model_bundle(artifact)


def test_model_bundle_load_rejects_malformed_probability_ensemble(tmp_path: Path) -> None:
    metadata = _valid_provenance()
    ensemble = cast(dict[str, object], metadata["probability_ensemble"])
    ensemble["poisson_weight"] = 0.8
    metadata["build_id"] = _provenance_build_id(metadata)
    bundle = ModelBundle(
        {},
        {},
        {},
        MODEL_FEATURES,
        cast(list[str], metadata["outcome_feature_names"]),
        metadata,
    )
    artifact = tmp_path / "bad-ensemble.joblib"
    save_model_bundle(bundle, artifact)

    with pytest.raises(ValueError, match="probability_ensemble"):
        load_model_bundle(artifact)


def test_model_bundle_load_rejects_build_id_not_bound_to_manifest(tmp_path: Path) -> None:
    metadata = _valid_provenance()
    metadata["build_id"] = "a" * 64
    bundle = ModelBundle(
        {},
        {},
        {},
        MODEL_FEATURES,
        cast(list[str], metadata["outcome_feature_names"]),
        metadata,
    )
    artifact = tmp_path / "unbound-build.joblib"
    save_model_bundle(bundle, artifact)

    with pytest.raises(ValueError, match="build_id"):
        load_model_bundle(artifact)


def test_build_id_binds_runtime_and_fitted_component_identity() -> None:
    baseline = _valid_provenance()
    identical = json.loads(json.dumps(baseline))
    changed_runtime = json.loads(json.dumps(baseline))
    changed_components = json.loads(json.dumps(baseline))
    cast(dict[str, str], changed_runtime["runtime"])["xgboost"] = "9.9.9"
    cast(dict[str, str], changed_components["fitted_components"])["outcome_model"] = (
        "replacement.Calibrator"
    )

    assert _provenance_build_id(identical) == baseline["build_id"]
    assert _provenance_build_id(changed_runtime) != baseline["build_id"]
    assert _provenance_build_id(changed_components) != baseline["build_id"]


def test_model_bundle_load_rejects_checksum_valid_training_cutoff_drift(
    tmp_path: Path,
) -> None:
    metadata = _valid_provenance()
    metadata["training_cutoff"] = "2024-01-30T00:00:00+00:00"
    bundle = ModelBundle(
        {},
        {},
        {},
        MODEL_FEATURES,
        cast(list[str], metadata["outcome_feature_names"]),
        metadata,
    )
    artifact = tmp_path / "cutoff-drift.joblib"
    save_model_bundle(bundle, artifact)

    with pytest.raises(ValueError, match="build_id"):
        load_model_bundle(artifact)


def test_model_bundle_load_rejects_training_cutoff_boundary_mismatch(tmp_path: Path) -> None:
    metadata = _valid_provenance()
    metadata["split_boundaries"] = {"train_end": "2024-01-30T00:00:00+00:00"}
    bundle = ModelBundle(
        {},
        {},
        {},
        MODEL_FEATURES,
        cast(list[str], metadata["outcome_feature_names"]),
        metadata,
    )
    artifact = tmp_path / "cutoff-boundary-mismatch.joblib"
    save_model_bundle(bundle, artifact)

    with pytest.raises(ValueError, match="training_cutoff"):
        load_model_bundle(artifact)


def test_model_bundle_load_rejects_training_cutoff_outside_data_coverage(
    tmp_path: Path,
) -> None:
    metadata = _valid_provenance()
    coverage = cast(dict[str, object], metadata["data_coverage"])
    coverage["start"] = "2024-02-01T00:00:00+00:00"
    coverage["end"] = "2024-02-29T00:00:00+00:00"
    metadata["build_id"] = _provenance_build_id(metadata)
    bundle = ModelBundle(
        {},
        {},
        {},
        MODEL_FEATURES,
        cast(list[str], metadata["outcome_feature_names"]),
        metadata,
    )
    artifact = tmp_path / "cutoff-outside-coverage.joblib"
    save_model_bundle(bundle, artifact)

    with pytest.raises(ValueError, match="training_cutoff"):
        load_model_bundle(artifact)


def test_training_cli_fails_when_no_bundle_is_created(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train_module, "train_outcome_model", lambda: None)

    assert train_module.main() == 1
