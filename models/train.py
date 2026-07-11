from __future__ import annotations

import hashlib
import json
import logging
import platform
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier, XGBRegressor

from features.pipeline import FeaturePipeline

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parent
MODEL_BUNDLE_PATH = MODELS_DIR / "model_bundle.joblib"
MODEL_SCHEMA_VERSION = "1"
MODEL_VERSION = "3.0.0"
RANDOM_SEED = 42
LABEL_ORDER = [0, 1, 2]
LABEL_NAMES = ["AWAY", "DRAW", "HOME"]
LABEL_MAP = {"AWAY_TEAM": 0, "DRAW": 1, "HOME_TEAM": 2}

MODEL_FEATURES = [
    "home_rolling_points",
    "home_rolling_gf",
    "home_rolling_ga",
    "home_history_count",
    "home_days_rest",
    "home_rest_missing",
    "away_rolling_points",
    "away_rolling_gf",
    "away_rolling_ga",
    "away_history_count",
    "away_days_rest",
    "away_rest_missing",
    "home_home_form",
    "home_home_count",
    "away_away_form",
    "away_away_count",
    "home_h2h_points",
    "away_h2h_points",
    "h2h_draws",
    "h2h_count",
    "home_elo",
    "away_elo",
    "elo_diff",
]
GOAL_FEATURES = ["predicted_home_goals", "predicted_away_goals", "predicted_goal_diff"]


@dataclass(frozen=True)
class TemporalSplit:
    train: pd.DataFrame
    calibration: pd.DataFrame
    test: pd.DataFrame
    holdout_hash: str


@dataclass
class ModelBundle:
    """Single versioned artifact used by both evaluation and live inference."""

    outcome_model: Any
    home_goal_model: Any
    away_goal_model: Any
    feature_names: list[str]
    outcome_feature_names: list[str]
    metadata: dict[str, Any]

    def validate_base_features(self, frame: pd.DataFrame) -> None:
        if list(frame.columns) != self.feature_names:
            raise ValueError(
                "inference frame does not match the ordered feature schema: "
                f"expected {self.feature_names!r}, got {list(frame.columns)!r}"
            )
        numeric = frame.apply(pd.to_numeric, errors="coerce")
        newly_missing = numeric.isna() & ~frame.isna()
        if newly_missing.any().any():
            raise ValueError("feature values must be numeric")
        if np.isinf(numeric.to_numpy(dtype=float)).any():
            raise ValueError("feature frame contains non-finite values")


def _row_key_hash(keys: pd.Series) -> str:
    payload = "\n".join(keys.astype(str)).encode()
    return hashlib.sha256(payload).hexdigest()


def chronological_split(
    frame: pd.DataFrame,
    *,
    train_fraction: float = 0.70,
    calibration_fraction: float = 0.15,
) -> TemporalSplit:
    """Split whole kickoff-time groups into train, calibration, and untouched test."""
    if (
        train_fraction <= 0
        or calibration_fraction <= 0
        or train_fraction + calibration_fraction >= 1
    ):
        raise ValueError("fractions must leave non-empty train, calibration, and test windows")
    required = {"row_key", "utc_date"}
    if missing := required - set(frame.columns):
        raise ValueError(f"split frame missing columns: {sorted(missing)}")

    ordered = frame.copy()
    ordered["utc_date"] = pd.to_datetime(ordered["utc_date"], utc=True, errors="raise")
    ordered = ordered.sort_values(["utc_date", "row_key"], kind="mergesort").reset_index(drop=True)
    if ordered["row_key"].duplicated().any():
        raise ValueError("split row keys must be unique")

    timestamps = ordered["utc_date"].drop_duplicates().tolist()
    if len(timestamps) < 3:
        raise ValueError("at least three distinct kickoff timestamps are required")
    train_groups = max(1, int(len(timestamps) * train_fraction))
    calibration_groups = max(1, int(len(timestamps) * calibration_fraction))
    if train_groups + calibration_groups >= len(timestamps):
        calibration_groups = 1
        train_groups = len(timestamps) - 2
    calibration_start = timestamps[train_groups]
    test_start = timestamps[train_groups + calibration_groups]

    train = ordered.loc[ordered["utc_date"] < calibration_start].reset_index(drop=True)
    calibration = ordered.loc[
        (ordered["utc_date"] >= calibration_start) & (ordered["utc_date"] < test_start)
    ].reset_index(drop=True)
    test = ordered.loc[ordered["utc_date"] >= test_start].reset_index(drop=True)
    if train.empty or calibration.empty or test.empty:
        raise ValueError("chronological split produced an empty window")
    if not (train["utc_date"].max() < calibration["utc_date"].min() < test["utc_date"].min()):
        raise AssertionError("chronological split boundaries overlap")
    return TemporalSplit(train, calibration, test, _row_key_hash(test["row_key"]))


def _goal_estimator() -> Pipeline:
    estimator = XGBRegressor(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.03,
        objective="count:poisson",
        colsample_bytree=0.7,
        subsample=0.7,
        reg_alpha=0.3,
        reg_lambda=1.0,
        random_state=RANDOM_SEED,
        n_jobs=1,
        verbosity=0,
    )
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", estimator)])


def generate_goal_oof_predictions(
    X: pd.DataFrame,
    y_home: pd.Series,
    y_away: pd.Series,
    times: pd.Series,
    row_keys: pd.Series,
    *,
    estimator_factory: Callable[[], Any] = _goal_estimator,
    n_splits: int = 5,
    min_train_rows: int = 30,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Generate expanding-window goal predictions with auditable fold cutoffs."""
    if not (len(X) == len(y_home) == len(y_away) == len(times) == len(row_keys)):
        raise ValueError("OOF inputs must have identical lengths")
    if n_splits < 1 or min_train_rows < 1:
        raise ValueError("n_splits and min_train_rows must be positive")

    ordered = X.reset_index(drop=True).copy()
    ordered["__time"] = pd.to_datetime(times.reset_index(drop=True), utc=True, errors="raise")
    ordered["__row_key"] = row_keys.reset_index(drop=True).astype(str)
    ordered["__home"] = y_home.reset_index(drop=True).to_numpy()
    ordered["__away"] = y_away.reset_index(drop=True).to_numpy()
    ordered = ordered.sort_values(["__time", "__row_key"], kind="mergesort").reset_index(drop=True)
    if len(ordered) <= min_train_rows:
        raise ValueError("not enough rows to create temporal OOF predictions")

    unique_times = ordered["__time"].drop_duplicates().tolist()
    cumulative = ordered.groupby("__time", sort=True).size().cumsum()
    warmup_end = next(
        (timestamp for timestamp, count in cumulative.items() if count >= min_train_rows), None
    )
    validation_times = [timestamp for timestamp in unique_times if timestamp > warmup_end]
    chunks = [chunk.tolist() for chunk in np.array_split(validation_times, n_splits) if len(chunk)]
    feature_columns = list(X.columns)
    predictions: list[pd.DataFrame] = []
    folds: list[dict[str, Any]] = []

    for fold_id, chunk in enumerate(chunks):
        validation_start = chunk[0]
        train_mask = ordered["__time"] < validation_start
        validation_mask = ordered["__time"].isin(chunk)
        train = ordered.loc[train_mask]
        validation = ordered.loc[validation_mask]
        if train.empty or validation.empty:
            continue
        home_model = estimator_factory()
        away_model = estimator_factory()
        home_model.fit(train[feature_columns], train["__home"])
        away_model.fit(train[feature_columns], train["__away"])
        max_train_time = train["__time"].max()
        fold_predictions = pd.DataFrame(
            {
                "row_key": validation["__row_key"].to_numpy(),
                "predicted_home_goals": home_model.predict(validation[feature_columns]),
                "predicted_away_goals": away_model.predict(validation[feature_columns]),
                "fold_id": fold_id,
                "max_train_time": max_train_time,
                "prediction_time": validation["__time"].to_numpy(),
            }
        )
        fold_predictions["predicted_goal_diff"] = (
            fold_predictions["predicted_home_goals"] - fold_predictions["predicted_away_goals"]
        )
        predictions.append(fold_predictions)
        folds.append(
            {
                "fold_id": fold_id,
                "train_rows": len(train),
                "validation_rows": len(validation),
                "max_train_time": max_train_time,
                "min_validation_time": validation["__time"].min(),
                "max_validation_time": validation["__time"].max(),
            }
        )

    if not predictions:
        raise ValueError("no OOF validation folds were produced")
    result = pd.concat(predictions, ignore_index=True)
    if (
        result["row_key"].duplicated().any()
        or not (result["max_train_time"] < result["prediction_time"]).all()
    ):
        raise AssertionError("OOF provenance is not strictly chronological")
    return result, folds


def calibrate_prefit(estimator: Any, X_calibration: Any, y_calibration: Any) -> Any:
    """Calibrate an already-fitted estimator without cloning or refitting it."""
    labels = np.unique(np.asarray(y_calibration))
    if not set(LABEL_ORDER).issubset(labels):
        raise ValueError("calibration window must contain all outcome classes")
    calibrator = CalibratedClassifierCV(FrozenEstimator(estimator), method="sigmoid")
    calibrator.fit(X_calibration, y_calibration)
    return calibrator


def _multiclass_brier(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    one_hot = np.eye(len(LABEL_ORDER))[y_true]
    return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def _classwise_ece(y_true: np.ndarray, probabilities: np.ndarray, n_bins: int) -> dict[str, float]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    result: dict[str, float] = {}
    for class_id, name in zip(LABEL_ORDER, LABEL_NAMES, strict=True):
        truth = (y_true == class_id).astype(float)
        confidence = probabilities[:, class_id]
        ece = 0.0
        for lower, upper in zip(edges[:-1], edges[1:], strict=True):
            mask = (confidence >= lower) & (
                (confidence <= upper) if upper == 1.0 else (confidence < upper)
            )
            if mask.any():
                ece += mask.mean() * abs(float(truth[mask].mean() - confidence[mask].mean()))
        result[name] = float(ece)
    return result


def compute_classification_metrics(
    y_train: np.ndarray | pd.Series,
    y_test: np.ndarray | pd.Series,
    probabilities: np.ndarray,
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute proper multiclass scores and training-derived baselines."""
    train = np.asarray(y_train, dtype=int)
    truth = np.asarray(y_test, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != (len(truth), len(LABEL_ORDER)):
        raise ValueError("probability matrix must have one column for each fixed label")
    row_sums = probabilities.sum(axis=1)
    if not np.isfinite(probabilities).all() or not np.allclose(row_sums, 1.0):
        raise ValueError("probabilities must be finite and sum to one")
    probabilities = probabilities / row_sums[:, np.newaxis]
    prediction = probabilities.argmax(axis=1)
    class_counts = np.bincount(train, minlength=len(LABEL_ORDER))
    majority_class = int(class_counts.argmax())
    priors = class_counts / class_counts.sum()
    prior_probabilities = np.tile(priors, (len(truth), 1))
    classwise_ece = _classwise_ece(truth, probabilities, n_bins)
    return {
        "sample_count": len(truth),
        "class_support": np.bincount(truth, minlength=len(LABEL_ORDER)).tolist(),
        "accuracy": float(accuracy_score(truth, prediction)),
        "log_loss": float(log_loss(truth, probabilities, labels=LABEL_ORDER)),
        "multiclass_brier": _multiclass_brier(truth, probabilities),
        "calibration": {
            "bins": n_bins,
            "classwise_ece": classwise_ece,
            "maximum_ece": max(classwise_ece.values()),
        },
        "majority_class": majority_class,
        "majority_accuracy": float(np.mean(truth == majority_class)),
        "training_class_priors": priors.tolist(),
        "prior_log_loss": float(log_loss(truth, prior_probabilities, labels=LABEL_ORDER)),
        "prior_multiclass_brier": _multiclass_brier(truth, prior_probabilities),
    }


def save_model_bundle(bundle: ModelBundle, path: str | Path = MODEL_BUNDLE_PATH) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, destination)
    manifest_path = destination.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(bundle.metadata, indent=2, default=str) + "\n")
    return destination


def load_model_bundle(path: str | Path = MODEL_BUNDLE_PATH) -> ModelBundle:
    bundle = joblib.load(Path(path))
    if not isinstance(bundle, ModelBundle):
        raise ValueError("artifact is not a compatible ModelBundle")
    if bundle.metadata.get("schema_version") != MODEL_SCHEMA_VERSION:
        raise ValueError("model bundle schema version is not supported")
    return bundle


def _stack_features(base: pd.DataFrame, home_model: Any, away_model: Any) -> pd.DataFrame:
    result = base.copy()
    result["predicted_home_goals"] = home_model.predict(base)
    result["predicted_away_goals"] = away_model.predict(base)
    result["predicted_goal_diff"] = result["predicted_home_goals"] - result["predicted_away_goals"]
    return result


def _classifier() -> Pipeline:
    estimator = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.03,
        objective="multi:softprob",
        eval_metric="mlogloss",
        num_class=3,
        colsample_bytree=0.7,
        subsample=0.7,
        reg_alpha=0.5,
        reg_lambda=1.5,
        random_state=RANDOM_SEED,
        n_jobs=1,
        verbosity=0,
    )
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", estimator)])


def train_outcome_model(
    *, artifact_path: str | Path = MODEL_BUNDLE_PATH, pipeline: FeaturePipeline | None = None
) -> ModelBundle | None:
    """Train, calibrate, evaluate, and persist one leakage-free stacked bundle."""
    frame = (pipeline or FeaturePipeline()).build_dataset()
    if frame.empty or len(frame) < 80:
        logger.warning("At least 80 finished matches are required; training skipped.")
        return None
    frame = frame.loc[frame["winner"].isin(LABEL_MAP)].copy()
    split = chronological_split(frame)
    y_train = split.train["winner"].map(LABEL_MAP).astype(int)
    y_calibration = split.calibration["winner"].map(LABEL_MAP).astype(int)
    y_test = split.test["winner"].map(LABEL_MAP).astype(int)

    min_train_rows = max(20, len(split.train) // 3)
    oof, fold_metadata = generate_goal_oof_predictions(
        split.train[MODEL_FEATURES],
        split.train["home_goals_ft"],
        split.train["away_goals_ft"],
        split.train["utc_date"],
        split.train["row_key"],
        min_train_rows=min_train_rows,
    )
    oof_train = split.train.merge(oof, on="row_key", how="inner", validate="one_to_one")
    outcome_features = MODEL_FEATURES + GOAL_FEATURES
    base_classifier = _classifier()
    base_classifier.fit(oof_train[outcome_features], oof_train["winner"].map(LABEL_MAP).astype(int))

    home_goal_model = _goal_estimator().fit(
        split.train[MODEL_FEATURES], split.train["home_goals_ft"]
    )
    away_goal_model = _goal_estimator().fit(
        split.train[MODEL_FEATURES], split.train["away_goals_ft"]
    )
    calibration_features = _stack_features(
        split.calibration[MODEL_FEATURES], home_goal_model, away_goal_model
    )
    test_features = _stack_features(split.test[MODEL_FEATURES], home_goal_model, away_goal_model)
    calibrated = calibrate_prefit(
        base_classifier, calibration_features[outcome_features], y_calibration
    )
    uncalibrated_probabilities = base_classifier.predict_proba(test_features[outcome_features])
    calibrated_probabilities = calibrated.predict_proba(test_features[outcome_features])
    metrics = compute_classification_metrics(y_train, y_test, calibrated_probabilities)
    metrics["uncalibrated"] = compute_classification_metrics(
        y_train, y_test, uncalibrated_probabilities
    )

    metadata: dict[str, Any] = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "model_name": "temporal-stacked-xgboost",
        "model_version": MODEL_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "training_cutoff": split.train["utc_date"].max().isoformat(),
        "feature_names": MODEL_FEATURES,
        "feature_dtypes": {name: str(split.train[name].dtype) for name in MODEL_FEATURES},
        "outcome_feature_names": outcome_features,
        "label_order": LABEL_NAMES,
        "missing_value_policy": "median imputation fitted independently inside each training fold/model",
        "seed": RANDOM_SEED,
        "split_boundaries": {
            "train_end": split.train["utc_date"].max().isoformat(),
            "calibration_start": split.calibration["utc_date"].min().isoformat(),
            "calibration_end": split.calibration["utc_date"].max().isoformat(),
            "test_start": split.test["utc_date"].min().isoformat(),
            "test_end": split.test["utc_date"].max().isoformat(),
        },
        "row_counts": {
            "train": len(split.train),
            "oof_train": len(oof_train),
            "calibration": len(split.calibration),
            "test": len(split.test),
        },
        "holdout_row_key_hash": split.holdout_hash,
        "oof_folds": fold_metadata,
        "metrics": metrics,
        "calibration_method": "sigmoid with sklearn FrozenEstimator",
        "runtime": {
            "python": platform.python_version(),
            "pandas": version("pandas"),
            "scikit_learn": version("scikit-learn"),
            "xgboost": version("xgboost"),
        },
        "limitations": [
            "Retrospective evaluation does not establish betting profitability.",
            "Historical xG, odds, injuries, lineups, and other snapshots are excluded without an as-of contract.",
        ],
    }
    bundle = ModelBundle(
        outcome_model=calibrated,
        home_goal_model=home_goal_model,
        away_goal_model=away_goal_model,
        feature_names=MODEL_FEATURES,
        outcome_feature_names=outcome_features,
        metadata=metadata,
    )
    save_model_bundle(bundle, artifact_path)
    logger.info("Saved model bundle to %s", artifact_path)
    logger.info("Holdout metrics: %s", metrics)
    return bundle


def train_goals_model() -> ModelBundle | None:
    """Compatibility entry point; goal models are now trained only inside the honest stack."""
    return train_outcome_model()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    train_outcome_model()
