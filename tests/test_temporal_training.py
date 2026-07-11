from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from models.train import (
    MODEL_FEATURES,
    ModelBundle,
    calibrate_prefit,
    chronological_split,
    compute_classification_metrics,
    generate_goal_oof_predictions,
    load_model_bundle,
    save_model_bundle,
)


def _timeline(size: int = 30) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "row_key": [f"test:{index}" for index in range(size)],
            "utc_date": pd.date_range("2024-01-01", periods=size, freq="D", tz="UTC"),
            "value": np.arange(size, dtype=float),
        }
    )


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


def test_calibration_does_not_refit_the_base_classifier() -> None:
    X_train = np.arange(90, dtype=float).reshape(30, 3)
    y_train = np.array([0, 1, 2] * 10)
    X_cal = np.arange(90, 180, dtype=float).reshape(30, 3)
    y_cal = np.array([0, 1, 2] * 10)
    classifier = LogisticRegression(random_state=42, max_iter=500).fit(X_train, y_train)
    coefficients = classifier.coef_.copy()

    calibrated = calibrate_prefit(classifier, X_cal, y_cal)

    np.testing.assert_array_equal(classifier.coef_, coefficients)
    assert calibrated.predict_proba(X_cal).shape == (30, 3)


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


def test_model_bundle_round_trip_enforces_schema_and_metadata(tmp_path: Path) -> None:
    metadata = {
        "schema_version": "1",
        "model_name": "temporal-stacked-xgboost",
        "model_version": "3.0.0",
        "training_cutoff": "2024-01-31T00:00:00+00:00",
    }
    bundle = ModelBundle(
        outcome_model={"kind": "outcome"},
        home_goal_model={"kind": "home"},
        away_goal_model={"kind": "away"},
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
    valid = pd.DataFrame([{name: 1.0 for name in MODEL_FEATURES}], columns=MODEL_FEATURES)
    loaded.validate_base_features(valid)
    with pytest.raises(ValueError, match="ordered feature schema"):
        loaded.validate_base_features(valid[MODEL_FEATURES[::-1]])
    with pytest.raises(ValueError, match="non-finite"):
        invalid = valid.copy()
        invalid.iloc[0, 0] = np.inf
        loaded.validate_base_features(invalid)
