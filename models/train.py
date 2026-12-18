from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import os
import pickle
import platform
import re
import subprocess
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
from sklearn.compose import ColumnTransformer
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from features.pipeline import DEFAULT_RATING_CONFIG, RATING_FEATURES, FeaturePipeline

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parent
MODEL_BUNDLE_PATH = MODELS_DIR / "model_bundle.joblib"
MODEL_SCHEMA_VERSION = "3"
HOLDOUT_CONTRACT_SCHEMA_VERSION = "1"
MODEL_VERSION = "4.0.1"
MODEL_NAME = "temporal-rating-stack"
RANDOM_SEED = 42
POISSON_BLEND_WEIGHT = 0.5
POISSON_MAX_GOALS = 10
LABEL_ORDER = [0, 1, 2]
LABEL_NAMES = ["AWAY", "DRAW", "HOME"]
LABEL_MAP = {"AWAY_TEAM": 0, "DRAW": 1, "HOME_TEAM": 2}
REQUIRED_PROVENANCE_FIELDS = frozenset(
    {
        "model_name",
        "model_version",
        "trainer_version",
        "training_cutoff",
        "build_id",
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
    }
)
BUILD_MANIFEST_FIELDS = (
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
    *RATING_FEATURES,
]
RATING_GOAL_COLUMNS = ["rating_home_goals", "rating_away_goals"]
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


def _frame_content_hash(frame: pd.DataFrame) -> str:
    """Hash ordered values and schema so frozen evaluation rows cannot drift silently."""
    ordered_columns = sorted(frame.columns)
    payload = frame[ordered_columns].to_json(
        orient="records",
        date_format="iso",
        date_unit="ns",
        double_precision=15,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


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
    if not (
        train["utc_date"].max() < calibration["utc_date"].min()
        and calibration["utc_date"].max() < test["utc_date"].min()
    ):
        raise AssertionError("chronological split boundaries overlap")
    return TemporalSplit(train, calibration, test, _row_key_hash(test["row_key"]))


def _holdout_contract(split: TemporalSplit, evaluation_version: str) -> dict[str, Any]:
    manifest = pd.concat([split.train, split.calibration, split.test], ignore_index=True)
    return {
        "contract_schema_version": HOLDOUT_CONTRACT_SCHEMA_VERSION,
        "evaluation_version": evaluation_version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "boundaries": {
            "train_end": split.train["utc_date"].max().isoformat(),
            "calibration_start": split.calibration["utc_date"].min().isoformat(),
            "calibration_end": split.calibration["utc_date"].max().isoformat(),
            "test_start": split.test["utc_date"].min().isoformat(),
            "test_end": split.test["utc_date"].max().isoformat(),
        },
        "row_keys": {
            "train": split.train["row_key"].astype(str).tolist(),
            "calibration": split.calibration["row_key"].astype(str).tolist(),
            "test": split.test["row_key"].astype(str).tolist(),
        },
        "holdout_row_key_hash": split.holdout_hash,
        "holdout_content_hash": _frame_content_hash(split.test),
        "manifest_content_hash": _frame_content_hash(manifest),
    }


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(content)
    temporary.replace(path)


def _split_from_contract(frame: pd.DataFrame, contract: dict[str, Any]) -> TemporalSplit:
    if contract.get("contract_schema_version") != HOLDOUT_CONTRACT_SCHEMA_VERSION:
        raise ValueError("frozen holdout contract schema version is not supported")
    row_keys = contract.get("row_keys")
    boundaries = contract.get("boundaries")
    if not isinstance(row_keys, dict) or not isinstance(boundaries, dict):
        raise ValueError("frozen holdout contract is missing its manifest or boundaries")
    try:
        train_keys = [str(key) for key in row_keys["train"]]
        calibration_keys = [str(key) for key in row_keys["calibration"]]
        test_keys = [str(key) for key in row_keys["test"]]
        test_end = pd.Timestamp(boundaries["test_end"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("frozen holdout contract is malformed") from exc

    manifest_keys = train_keys + calibration_keys + test_keys
    if len(set(manifest_keys)) != len(manifest_keys):
        raise ValueError("frozen holdout contract row keys must be unique and disjoint")
    ordered = frame.copy()
    ordered["utc_date"] = pd.to_datetime(ordered["utc_date"], utc=True, errors="raise")
    ordered["row_key"] = ordered["row_key"].astype(str)
    ordered = ordered.sort_values(["utc_date", "row_key"], kind="mergesort").reset_index(drop=True)
    if ordered["row_key"].duplicated().any():
        raise ValueError("split row keys must be unique")
    current_keys = set(ordered["row_key"])
    missing = set(manifest_keys) - current_keys
    if missing:
        raise ValueError(f"frozen holdout manifest rows are missing: {sorted(missing)!r}")
    historical_keys = set(ordered.loc[ordered["utc_date"] <= test_end, "row_key"])
    unexpected = historical_keys - set(manifest_keys)
    if unexpected:
        raise ValueError(
            "dataset contains historical rows outside its manifest; rotate the evaluation version "
            f"explicitly to create a new holdout: {sorted(unexpected)!r}"
        )

    indexed = ordered.set_index("row_key", drop=False)
    train = indexed.loc[train_keys].reset_index(drop=True)
    calibration = indexed.loc[calibration_keys].reset_index(drop=True)
    test = indexed.loc[test_keys].reset_index(drop=True)
    holdout_hash = _row_key_hash(test["row_key"])
    if holdout_hash != contract.get("holdout_row_key_hash"):
        raise ValueError("frozen holdout row-key hash does not match its manifest")
    if _frame_content_hash(test) != contract.get("holdout_content_hash"):
        raise ValueError("frozen holdout content changed; rotate the evaluation version explicitly")
    manifest = pd.concat([train, calibration, test], ignore_index=True)
    if _frame_content_hash(manifest) != contract.get("manifest_content_hash"):
        raise ValueError(
            "frozen evaluation content changed; rotate the evaluation version explicitly"
        )
    if not (
        train["utc_date"].max() < calibration["utc_date"].min()
        and calibration["utc_date"].max() < test["utc_date"].min()
    ):
        raise ValueError("frozen holdout contract boundaries are no longer chronological")
    return TemporalSplit(train, calibration, test, holdout_hash)


def freeze_chronological_split(
    frame: pd.DataFrame,
    *,
    contract_path: str | Path,
    evaluation_version: str,
    allow_new_evaluation: bool = False,
    train_fraction: float = 0.70,
    calibration_fraction: float = 0.15,
) -> TemporalSplit:
    """Create or reuse an explicit split manifest, failing closed on evaluation drift."""
    if (
        not evaluation_version.strip()
        or len(evaluation_version) > 20
        or re.fullmatch(r"[A-Za-z0-9_.-]+", evaluation_version) is None
    ):
        raise ValueError(
            "evaluation version must be a persistable model identity of 1-20 letters, "
            "numbers, dots, underscores, or hyphens"
        )
    destination = Path(contract_path)
    if destination.exists():
        contract = json.loads(destination.read_text())
        existing_version = contract.get("evaluation_version")
        if not isinstance(existing_version, str) or not existing_version:
            raise ValueError("frozen holdout contract has no valid evaluation version")
        if allow_new_evaluation:
            if existing_version == evaluation_version:
                raise ValueError(
                    "holdout rotation requires a new evaluation version so persisted model "
                    "identity cannot be reused"
                )
        elif existing_version != evaluation_version:
            raise ValueError(
                "frozen holdout evaluation version differs; pass allow_new_evaluation=True "
                "only for an intentional model/evaluation rotation"
            )
        else:
            return _split_from_contract(frame, contract)

    split = chronological_split(
        frame,
        train_fraction=train_fraction,
        calibration_fraction=calibration_fraction,
    )
    _write_json_atomic(destination, _holdout_contract(split, evaluation_version))
    return split


def log_goal_rates(values: Any) -> np.ndarray:
    """Log-transform rating-implied goal rates, clipped away from zero.

    Module-level (not a lambda) so fitted pipelines remain picklable by reference.
    """
    return np.log(np.clip(np.asarray(values, dtype=float), 0.05, 10.0))


def _goal_estimator() -> Pipeline:
    """Poisson GLM anchored on the online ratings' expected goals.

    The ratings already encode team strength; the GLM re-scales their log goal rates to
    the training window. It replaced an XGBoost count regressor on rolling form, which
    was noisier and scored worse on every evaluated league.
    """
    log_rates = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(log_goal_rates, feature_names_out="one-to-one")),
        ]
    )
    return Pipeline(
        [
            (
                "rating_rates",
                ColumnTransformer([("log_rates", log_rates, RATING_GOAL_COLUMNS)]),
            ),
            ("model", PoissonRegressor(alpha=1e-4, max_iter=1000)),
        ]
    )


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
    if train.size == 0:
        raise ValueError("training labels cannot be empty")
    if truth.size == 0:
        raise ValueError("evaluation labels cannot be empty")
    if probabilities.shape != (len(truth), len(LABEL_ORDER)):
        raise ValueError("probability matrix must have one column for each fixed label")
    row_sums = probabilities.sum(axis=1)
    if not np.isfinite(probabilities).all() or not np.allclose(row_sums, 1.0):
        raise ValueError("probabilities must be finite and sum to one")
    probabilities = probabilities / row_sums[:, np.newaxis]
    maxima = probabilities.max(axis=1, keepdims=True)
    unique_prediction = np.sum(probabilities == maxima, axis=1) == 1
    prediction = probabilities[unique_prediction].argmax(axis=1)
    class_counts = np.bincount(train, minlength=len(LABEL_ORDER))
    majority_class = int(class_counts.argmax())
    priors = class_counts / class_counts.sum()
    prior_probabilities = np.tile(priors, (len(truth), 1))
    classwise_ece = _classwise_ece(truth, probabilities, n_bins)
    return {
        "sample_count": len(truth),
        "class_support": np.bincount(truth, minlength=len(LABEL_ORDER)).tolist(),
        "accuracy": (
            float(accuracy_score(truth[unique_prediction], prediction))
            if unique_prediction.any()
            else None
        ),
        "accuracy_sample_count": int(unique_prediction.sum()),
        "abstention_count": int((~unique_prediction).sum()),
        "accuracy_coverage": float(unique_prediction.mean()),
        "log_loss": float(log_loss(truth, probabilities, labels=LABEL_ORDER)),
        "multiclass_brier": _multiclass_brier(truth, probabilities),
        "calibration": {
            "bins": n_bins,
            "classwise_ece": classwise_ece,
            "maximum_ece": max(classwise_ece.values()),
        },
        "majority_class": majority_class,
        "majority_accuracy": (
            float(np.mean(truth[unique_prediction] == majority_class))
            if unique_prediction.any()
            else None
        ),
        "majority_accuracy_sample_count": int(unique_prediction.sum()),
        "training_class_priors": priors.tolist(),
        "prior_log_loss": float(log_loss(truth, prior_probabilities, labels=LABEL_ORDER)),
        "prior_multiclass_brier": _multiclass_brier(truth, prior_probabilities),
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as artifact_file:
        for chunk in iter(lambda: artifact_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model_bundle_checksum(path: str | Path = MODEL_BUNDLE_PATH) -> str:
    artifact = Path(path)
    checksum_path = artifact.with_suffix(".sha256")
    try:
        expected = checksum_path.read_text().split()[0]
    except (FileNotFoundError, IndexError) as exc:
        raise ValueError("model bundle checksum sidecar is missing or malformed") from exc
    if re.fullmatch(r"[0-9a-f]{64}", expected) is None:
        raise ValueError("model bundle checksum sidecar is missing or malformed")
    actual = _sha256_file(artifact)
    if actual != expected:
        raise ValueError("model bundle checksum verification failed")
    return actual


def save_model_bundle(bundle: ModelBundle, path: str | Path = MODEL_BUNDLE_PATH) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, destination)
    artifact_sha256 = _sha256_file(destination)
    manifest_path = destination.with_suffix(".manifest.json")
    manifest = {**bundle.metadata, "artifact_sha256": artifact_sha256}
    _write_text_atomic(manifest_path, json.dumps(manifest, indent=2, default=str) + "\n")
    _write_text_atomic(
        destination.with_suffix(".sha256"),
        f"{artifact_sha256}  {destination.name}\n",
    )
    return destination


def _parse_utc_provenance_timestamp(value: object, field: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"model bundle provenance field {field} is malformed")
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"model bundle provenance field {field} is malformed") from exc
    if timestamp.tzinfo is None or timestamp.utcoffset() != timezone.utc.utcoffset(timestamp):
        raise ValueError(f"model bundle provenance field {field} must be UTC")
    return timestamp


def _validate_string_list(value: object, field: str) -> list[str]:
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(item, str) or not item.strip() for item in value)
    ):
        raise ValueError(f"model bundle provenance field {field} is malformed")
    if "unavailable" in value and value != ["unavailable"]:
        raise ValueError(f"model bundle provenance field {field} has an invalid sentinel")
    return value


def _validate_estimator_parameters(value: object) -> None:
    expected_groups = {"goal_model", "outcome_model", "calibration"}
    if not isinstance(value, dict) or set(value) != expected_groups:
        raise ValueError("model bundle provenance estimator_parameters is malformed")
    for group in expected_groups:
        parameters = value[group]
        if not isinstance(parameters, list) or not parameters:
            raise ValueError("model bundle provenance estimator_parameters is malformed")
        names: list[str] = []
        for parameter in parameters:
            if not isinstance(parameter, dict) or set(parameter) != {"name", "value"}:
                raise ValueError("model bundle provenance estimator_parameters is malformed")
            name = parameter["name"]
            if not isinstance(name, str) or not name.strip():
                raise ValueError("model bundle provenance estimator_parameters is malformed")
            names.append(name)
            try:
                json.dumps(parameter["value"], allow_nan=False, sort_keys=True)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "model bundle provenance estimator_parameters is malformed"
                ) from exc
        if names != sorted(names) or len(names) != len(set(names)):
            raise ValueError("model bundle provenance estimator_parameters must be ordered")


def _validate_data_coverage(value: object) -> tuple[datetime, datetime]:
    expected_fields = {"sources", "competitions", "seasons", "start", "end"}
    if not isinstance(value, dict) or set(value) != expected_fields:
        raise ValueError("model bundle provenance data_coverage is malformed")
    for field in ("sources", "competitions", "seasons"):
        values = _validate_string_list(value[field], f"data_coverage.{field}")
        if values != sorted(set(values)):
            raise ValueError(f"model bundle provenance data_coverage.{field} must be ordered")
    start = _parse_utc_provenance_timestamp(value["start"], "data_coverage.start")
    end = _parse_utc_provenance_timestamp(value["end"], "data_coverage.end")
    if start > end:
        raise ValueError("model bundle provenance data_coverage range is malformed")
    return start, end


def _provenance_build_id(metadata: dict[str, Any]) -> str:
    manifest = {field: metadata[field] for field in BUILD_MANIFEST_FIELDS}
    return hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _fitted_state_hash(
    outcome_model: object,
    home_goal_model: object,
    away_goal_model: object,
) -> str:
    """Hash fitted estimator payloads independently of mutable bundle metadata."""
    component_hashes = {
        "away_goal_model": joblib.hash(away_goal_model, hash_name="sha1", coerce_mmap=True),
        "home_goal_model": joblib.hash(home_goal_model, hash_name="sha1", coerce_mmap=True),
        "outcome_model": joblib.hash(outcome_model, hash_name="sha1", coerce_mmap=True),
    }
    return hashlib.sha256(
        json.dumps(component_hashes, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _normalize_fitted_components(*components: Any) -> tuple[Any, ...]:
    """Round-trip once so identity hashes the exact persisted fitted representation."""
    payload = io.BytesIO()
    joblib.dump(components, payload, compress=0)
    payload.seek(0)
    loaded = joblib.load(payload)
    if not isinstance(loaded, tuple) or len(loaded) != len(components):
        raise ValueError("fitted component serialization round-trip is malformed")
    return loaded


def _runtime_provenance() -> dict[str, str]:
    return {
        "joblib": version("joblib"),
        "numpy": version("numpy"),
        "pandas": version("pandas"),
        "python": platform.python_version(),
        "scikit_learn": version("scikit-learn"),
        "scipy": version("scipy"),
    }


def _qualified_component_name(component: object) -> str:
    component_type = type(component)
    return f"{component_type.__module__}.{component_type.__qualname__}"


def _fitted_component_provenance(
    outcome_model: object,
    outcome_base_model: object,
    home_goal_model: object,
    away_goal_model: object,
) -> dict[str, str]:
    return {
        "away_goal_model": _qualified_component_name(away_goal_model),
        "home_goal_model": _qualified_component_name(home_goal_model),
        "outcome_base_model": _qualified_component_name(outcome_base_model),
        "outcome_model": _qualified_component_name(outcome_model),
    }


def _validate_string_mapping(value: object, field: str) -> dict[str, str]:
    if not isinstance(value, dict) or not value:
        raise ValueError(f"model bundle provenance {field} is malformed")
    normalized = {str(key): item for key, item in value.items()}
    if list(normalized) != sorted(normalized) or any(
        not key.strip() or not isinstance(item, str) or not item.strip()
        for key, item in normalized.items()
    ):
        raise ValueError(f"model bundle provenance {field} is malformed")
    return normalized


def _validate_probability_ensemble(value: object) -> None:
    required = {"strategy", "classifier_weight", "poisson_weight", "poisson_max_goals"}
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError("model bundle provenance probability_ensemble is malformed")
    if value["strategy"] != "fixed-linear-blend":
        raise ValueError("model bundle provenance probability_ensemble is malformed")
    weights = (value["classifier_weight"], value["poisson_weight"])
    if any(isinstance(weight, bool) or not isinstance(weight, (int, float)) for weight in weights):
        raise ValueError("model bundle provenance probability_ensemble is malformed")
    classifier_weight, poisson_weight = (float(weight) for weight in weights)
    if (
        not math.isfinite(classifier_weight)
        or not math.isfinite(poisson_weight)
        or not 0.0 <= classifier_weight <= 1.0
        or not 0.0 <= poisson_weight <= 1.0
        or not math.isclose(classifier_weight + poisson_weight, 1.0)
    ):
        raise ValueError("model bundle provenance probability_ensemble is malformed")
    max_goals = value["poisson_max_goals"]
    if isinstance(max_goals, bool) or not isinstance(max_goals, int) or not 1 <= max_goals <= 20:
        raise ValueError("model bundle provenance probability_ensemble is malformed")


def _validate_model_bundle_provenance(bundle: ModelBundle) -> None:
    metadata = bundle.metadata
    if missing := REQUIRED_PROVENANCE_FIELDS - metadata.keys():
        raise ValueError(f"model bundle provenance is incomplete: {sorted(missing)}")
    for field in ("model_name", "model_version", "trainer_version"):
        if not isinstance(metadata[field], str) or not metadata[field].strip():
            raise ValueError(f"model bundle provenance field {field} is malformed")
    revision = metadata["code_revision"]
    if revision != "unavailable" and (
        not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40,64}", revision) is None
    ):
        raise ValueError("model bundle provenance field code_revision is malformed")
    for field in ("build_id", "source_tree_hash", "frozen_manifest_hash"):
        if re.fullmatch(r"[0-9a-f]{64}", str(metadata[field])) is None:
            raise ValueError(f"model bundle provenance field {field} is malformed")
    training_cutoff = _parse_utc_provenance_timestamp(
        metadata["training_cutoff"], "training_cutoff"
    )
    feature_names = _validate_string_list(metadata["feature_names"], "feature_names")
    outcome_feature_names = _validate_string_list(
        metadata["outcome_feature_names"], "outcome_feature_names"
    )
    if (
        feature_names != bundle.feature_names
        or outcome_feature_names != bundle.outcome_feature_names
    ):
        raise ValueError("model bundle provenance feature schema does not match the artifact")
    if not isinstance(metadata["seed"], int) or isinstance(metadata["seed"], bool):
        raise ValueError("model bundle provenance field seed is malformed")
    _validate_estimator_parameters(metadata["estimator_parameters"])
    _validate_string_mapping(metadata["runtime"], "runtime")
    _validate_string_mapping(metadata["fitted_components"], "fitted_components")
    if re.fullmatch(r"[0-9a-f]{64}", str(metadata["fitted_state_hash"])) is None:
        raise ValueError("model bundle provenance field fitted_state_hash is malformed")
    _validate_probability_ensemble(metadata["probability_ensemble"])
    if metadata["data_kind"] not in {"historical", "synthetic"}:
        raise ValueError("model bundle provenance field data_kind is malformed")
    if metadata["fitted_state_hash"] != _fitted_state_hash(
        bundle.outcome_model, bundle.home_goal_model, bundle.away_goal_model
    ):
        raise ValueError("model bundle fitted state does not match its immutable identity")
    coverage_start, coverage_end = _validate_data_coverage(metadata["data_coverage"])
    if not coverage_start <= training_cutoff <= coverage_end:
        raise ValueError("model bundle provenance training_cutoff is outside data_coverage")
    split_boundaries = metadata.get("split_boundaries")
    if split_boundaries is not None:
        if not isinstance(split_boundaries, dict) or "train_end" not in split_boundaries:
            raise ValueError("model bundle provenance split_boundaries is malformed")
        train_end = _parse_utc_provenance_timestamp(
            split_boundaries["train_end"], "split_boundaries.train_end"
        )
        if training_cutoff != train_end:
            raise ValueError(
                "model bundle provenance training_cutoff does not match split_boundaries.train_end"
            )
    if metadata["build_id"] != _provenance_build_id(metadata):
        raise ValueError("model bundle provenance build_id does not match its manifest")


def load_model_bundle(path: str | Path = MODEL_BUNDLE_PATH) -> ModelBundle:
    artifact = Path(path)
    verify_model_bundle_checksum(artifact)
    try:
        bundle = joblib.load(artifact)
    except (AttributeError, ImportError, EOFError, pickle.UnpicklingError) as exc:
        # Bundles saved by `python -m models.train` before trainer 4.0.0 reference
        # `__main__.ModelBundle`; artifacts from removed code paths cannot be imported.
        raise ValueError(
            "model bundle could not be deserialized by this version of the code; "
            "retrain it with `python -m models.train`"
        ) from exc
    if not isinstance(bundle, ModelBundle):
        raise ValueError("artifact is not a compatible ModelBundle")
    if bundle.metadata.get("schema_version") != MODEL_SCHEMA_VERSION:
        raise ValueError("model bundle schema version is not supported")
    _validate_model_bundle_provenance(bundle)
    return bundle


def _stack_features(base: pd.DataFrame, home_model: Any, away_model: Any) -> pd.DataFrame:
    result = base.copy()
    result["predicted_home_goals"] = home_model.predict(base)
    result["predicted_away_goals"] = away_model.predict(base)
    result["predicted_goal_diff"] = result["predicted_home_goals"] - result["predicted_away_goals"]
    return result


def poisson_outcome_probabilities(
    predicted_home_goals: Any,
    predicted_away_goals: Any,
    *,
    max_goals: int = POISSON_MAX_GOALS,
) -> np.ndarray:
    """Convert independent Poisson goal rates to [away, draw, home] probabilities."""
    if max_goals < 1:
        raise ValueError("max_goals must be positive")
    home_rates = np.asarray(predicted_home_goals, dtype=float)
    away_rates = np.asarray(predicted_away_goals, dtype=float)
    if home_rates.ndim != 1 or away_rates.ndim != 1 or home_rates.shape != away_rates.shape:
        raise ValueError("home and away goal rates must be equal-length vectors")
    if not np.isfinite(home_rates).all() or not np.isfinite(away_rates).all():
        raise ValueError("goal rates must be finite")
    if (home_rates < 0.0).any() or (away_rates < 0.0).any():
        raise ValueError("goal rates cannot be negative")

    probabilities: list[np.ndarray] = []
    for home_rate, away_rate in zip(home_rates, away_rates, strict=True):
        home_rate = float(np.clip(home_rate, 0.05, 6.0))
        away_rate = float(np.clip(away_rate, 0.05, 6.0))
        home_pmf = np.empty(max_goals + 1, dtype=float)
        away_pmf = np.empty(max_goals + 1, dtype=float)
        home_pmf[0] = math.exp(-home_rate)
        away_pmf[0] = math.exp(-away_rate)
        for goals in range(1, max_goals + 1):
            home_pmf[goals] = home_pmf[goals - 1] * home_rate / goals
            away_pmf[goals] = away_pmf[goals - 1] * away_rate / goals
        score_matrix = np.outer(home_pmf, away_pmf)
        row = np.array(
            [
                np.triu(score_matrix, k=1).sum(),
                np.trace(score_matrix),
                np.tril(score_matrix, k=-1).sum(),
            ],
            dtype=float,
        )
        probabilities.append(row / row.sum())
    return np.vstack(probabilities) if probabilities else np.empty((0, len(LABEL_ORDER)))


def blend_outcome_probabilities(
    classifier_probabilities: Any,
    poisson_probabilities: Any,
    *,
    poisson_weight: float = POISSON_BLEND_WEIGHT,
) -> np.ndarray:
    """Blend classifier and score-model probabilities with a fixed persisted weight."""
    if not 0.0 <= poisson_weight <= 1.0:
        raise ValueError("poisson_weight must be between 0 and 1")
    classifier = np.asarray(classifier_probabilities, dtype=float)
    score_model = np.asarray(poisson_probabilities, dtype=float)
    if classifier.shape != score_model.shape or classifier.ndim != 2 or classifier.shape[1] != 3:
        raise ValueError("probability matrices must have matching N x 3 shapes")
    if not np.isfinite(classifier).all() or not np.isfinite(score_model).all():
        raise ValueError("probability matrices must be finite")
    blended = (1.0 - poisson_weight) * classifier + poisson_weight * score_model
    row_sums = blended.sum(axis=1, keepdims=True)
    if (blended < 0.0).any() or (row_sums <= 0.0).any():
        raise ValueError("probability matrices must be non-negative with positive row sums")
    return blended / row_sums


def _classifier() -> Pipeline:
    """Strongly regularized multinomial logistic regression over all as-of features.

    On roughly 2,000-4,000 training matches the linear model generalized better than the
    previous depth-3 XGBoost classifier, which overfit once rating features were added.
    """
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(C=0.05, max_iter=5000)),
        ]
    )


def _source_revision() -> str:
    configured = os.getenv("FOOTBALL_SOURCE_REVISION", "").strip()
    if configured:
        return configured
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=MODELS_DIR.parent,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return "unavailable"
    return result.stdout.strip() or "unavailable"


def _source_tree_hash() -> str:
    root = MODELS_DIR.parent
    source_paths = [
        path
        for package in (
            "api",
            "config",
            "dashboard",
            "db",
            "features",
            "models",
            "migrations",
            "scrapers",
        )
        for path in (root / package).rglob("*.py")
    ]
    source_paths.extend(
        path
        for path in (root / "scheduler.py", root / "backfill.py", root / "seed_accuracy.py")
        if path.is_file()
    )
    digest = hashlib.sha256()
    for path in sorted(source_paths, key=lambda candidate: candidate.relative_to(root).as_posix()):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _parameter_value(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_parameter_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _parameter_value(item) for key, item in sorted(value.items())}
    return f"{type(value).__module__}.{type(value).__qualname__}"


def _ordered_estimator_parameters(estimator: Any) -> list[dict[str, Any]]:
    parameters = estimator.get_params(deep=True)
    return [
        {"name": name, "value": _parameter_value(parameters[name])} for name in sorted(parameters)
    ]


def _data_coverage(frame: pd.DataFrame) -> dict[str, Any]:
    def values(*columns: str) -> list[str]:
        for column in columns:
            if column in frame:
                resolved = sorted({str(value) for value in frame[column].dropna().tolist()})
                if resolved:
                    return resolved
        return ["unavailable"]

    timestamps = pd.to_datetime(frame["utc_date"], utc=True, errors="raise")
    return {
        "sources": values("source", "data_source"),
        "competitions": values("competition_name", "league_key", "competition_id"),
        "seasons": values("season"),
        "start": timestamps.min().isoformat(),
        "end": timestamps.max().isoformat(),
    }


@dataclass
class FittedSplit:
    """Fitted components and frozen-holdout metrics for one temporal split."""

    calibrated: Any
    base_classifier: Any
    home_goal_model: Any
    away_goal_model: Any
    outcome_features: list[str]
    metrics: dict[str, Any]
    fold_metadata: list[dict[str, Any]]
    oof_train_rows: int
    test_probabilities: np.ndarray


def fit_and_evaluate_split(
    split: TemporalSplit, feature_columns: list[str] | None = None
) -> FittedSplit:
    """Fit goal models, the stacked classifier and its calibration, then score the holdout.

    This is the single training path shared by ``train_outcome_model`` and the
    reproducible benchmark in ``evaluation.rolling``. ``feature_columns`` defaults to
    ``MODEL_FEATURES``; experiments may pass a superset (the goal models only read the
    rating columns), but bundles are always trained on ``MODEL_FEATURES``.
    """
    base_features = list(feature_columns) if feature_columns is not None else MODEL_FEATURES
    y_train = split.train["winner"].map(LABEL_MAP).astype(int)
    y_calibration = split.calibration["winner"].map(LABEL_MAP).astype(int)
    y_test = split.test["winner"].map(LABEL_MAP).astype(int)

    min_train_rows = max(20, len(split.train) // 3)
    oof, fold_metadata = generate_goal_oof_predictions(
        split.train[base_features],
        split.train["home_goals_ft"],
        split.train["away_goals_ft"],
        split.train["utc_date"],
        split.train["row_key"],
        estimator_factory=_goal_estimator,
        min_train_rows=min_train_rows,
    )
    oof_train = split.train.merge(oof, on="row_key", how="inner", validate="one_to_one")
    outcome_features = base_features + GOAL_FEATURES
    base_classifier = _classifier()
    base_classifier.fit(oof_train[outcome_features], oof_train["winner"].map(LABEL_MAP).astype(int))

    home_goal_model = _goal_estimator().fit(
        split.train[base_features], split.train["home_goals_ft"]
    )
    away_goal_model = _goal_estimator().fit(
        split.train[base_features], split.train["away_goals_ft"]
    )
    calibration_features = _stack_features(
        split.calibration[base_features], home_goal_model, away_goal_model
    )
    test_features = _stack_features(split.test[base_features], home_goal_model, away_goal_model)
    calibrated = calibrate_prefit(
        base_classifier, calibration_features[outcome_features], y_calibration
    )
    uncalibrated_probabilities = base_classifier.predict_proba(test_features[outcome_features])
    calibrated_probabilities = calibrated.predict_proba(test_features[outcome_features])
    poisson_probabilities = poisson_outcome_probabilities(
        test_features["predicted_home_goals"], test_features["predicted_away_goals"]
    )
    ensemble_probabilities = blend_outcome_probabilities(
        calibrated_probabilities,
        poisson_probabilities,
        poisson_weight=POISSON_BLEND_WEIGHT,
    )
    metrics = compute_classification_metrics(y_train, y_test, ensemble_probabilities)
    metrics["classifier_only"] = compute_classification_metrics(
        y_train, y_test, calibrated_probabilities
    )
    metrics["poisson_only"] = compute_classification_metrics(y_train, y_test, poisson_probabilities)
    metrics["uncalibrated"] = compute_classification_metrics(
        y_train, y_test, uncalibrated_probabilities
    )
    calibrated, home_goal_model, away_goal_model = _normalize_fitted_components(
        calibrated, home_goal_model, away_goal_model
    )
    return FittedSplit(
        calibrated=calibrated,
        base_classifier=base_classifier,
        home_goal_model=home_goal_model,
        away_goal_model=away_goal_model,
        outcome_features=outcome_features,
        metrics=metrics,
        fold_metadata=fold_metadata,
        oof_train_rows=len(oof_train),
        test_probabilities=ensemble_probabilities,
    )


def train_outcome_model(
    *,
    artifact_path: str | Path = MODEL_BUNDLE_PATH,
    holdout_contract_path: str | Path | None = None,
    evaluation_version: str = MODEL_VERSION,
    allow_new_evaluation: bool = False,
    pipeline: Any | None = None,
) -> ModelBundle | None:
    """Train, calibrate, evaluate, and persist one leakage-free stacked bundle."""
    frame = (pipeline or FeaturePipeline()).build_dataset()
    if frame.empty or len(frame) < 80:
        logger.warning("At least 80 finished matches are required; training skipped.")
        return None
    frame = frame.loc[frame["winner"].isin(LABEL_MAP)].copy()
    artifact = Path(artifact_path)
    contract_path = (
        Path(holdout_contract_path)
        if holdout_contract_path is not None
        else artifact.with_suffix(".holdout.json")
    )
    split = freeze_chronological_split(
        frame,
        contract_path=contract_path,
        evaluation_version=evaluation_version,
        allow_new_evaluation=allow_new_evaluation,
    )
    holdout_contract = json.loads(contract_path.read_text())
    fitted = fit_and_evaluate_split(split)
    calibrated = fitted.calibrated
    base_classifier = fitted.base_classifier
    home_goal_model = fitted.home_goal_model
    away_goal_model = fitted.away_goal_model
    metrics = fitted.metrics
    fold_metadata = fitted.fold_metadata
    outcome_features = fitted.outcome_features

    code_revision = _source_revision()
    source_tree_hash = _source_tree_hash()
    estimator_parameters = {
        "goal_model": _ordered_estimator_parameters(_goal_estimator()),
        "outcome_model": _ordered_estimator_parameters(_classifier()),
        "calibration": [
            {"name": "base_estimator", "value": "sklearn.frozen.FrozenEstimator"},
            {"name": "method", "value": "sigmoid"},
        ],
    }
    probability_ensemble = {
        "strategy": "fixed-linear-blend",
        "classifier_weight": 1.0 - POISSON_BLEND_WEIGHT,
        "poisson_weight": POISSON_BLEND_WEIGHT,
        "poisson_max_goals": POISSON_MAX_GOALS,
    }
    data_coverage = _data_coverage(frame)
    training_cutoff = split.train["utc_date"].max().isoformat()
    runtime = _runtime_provenance()
    fitted_components = _fitted_component_provenance(
        calibrated, base_classifier, home_goal_model, away_goal_model
    )
    fitted_state_hash = _fitted_state_hash(calibrated, home_goal_model, away_goal_model)
    sources = data_coverage["sources"]
    data_kind = (
        "synthetic"
        if any(
            token in source.lower()
            for source in sources
            for token in ("synthetic", "demo", "fixture")
        )
        else "historical"
    )
    build_manifest = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "model_name": MODEL_NAME,
        "model_version": evaluation_version,
        "trainer_version": MODEL_VERSION,
        "training_cutoff": training_cutoff,
        "code_revision": code_revision,
        "source_tree_hash": source_tree_hash,
        "feature_names": MODEL_FEATURES,
        "outcome_feature_names": outcome_features,
        "estimator_parameters": estimator_parameters,
        "data_coverage": data_coverage,
        "frozen_manifest_hash": holdout_contract["manifest_content_hash"],
        "runtime": runtime,
        "fitted_components": fitted_components,
        "fitted_state_hash": fitted_state_hash,
        "probability_ensemble": probability_ensemble,
        "data_kind": data_kind,
        "seed": RANDOM_SEED,
    }
    build_id = _provenance_build_id(build_manifest)
    metadata: dict[str, Any] = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "model_name": MODEL_NAME,
        "model_version": evaluation_version,
        "trainer_version": MODEL_VERSION,
        "evaluation_version": evaluation_version,
        "build_id": build_id,
        "code_revision": code_revision,
        "source_tree_hash": source_tree_hash,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "training_cutoff": training_cutoff,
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
            "oof_train": fitted.oof_train_rows,
            "calibration": len(split.calibration),
            "test": len(split.test),
        },
        "holdout_row_key_hash": split.holdout_hash,
        "holdout_content_hash": holdout_contract["holdout_content_hash"],
        "frozen_manifest_hash": holdout_contract["manifest_content_hash"],
        "holdout_contract_schema_version": holdout_contract["contract_schema_version"],
        "estimator_parameters": estimator_parameters,
        "data_coverage": data_coverage,
        "fitted_components": fitted_components,
        "fitted_state_hash": fitted_state_hash,
        "probability_ensemble": probability_ensemble,
        "data_kind": data_kind,
        "oof_folds": fold_metadata,
        "metrics": metrics,
        "calibration_method": "sigmoid with sklearn FrozenEstimator before fixed Poisson blend",
        "runtime": runtime,
        "feature_parameters": DEFAULT_RATING_CONFIG.as_dict(),
        "limitations": [
            "Retrospective evaluation does not establish betting profitability.",
            "Historical xG, odds, injuries, lineups, and other snapshots are excluded without an as-of contract.",
            "The score-probability component assumes independent Poisson home and away goals.",
            "Team ratings assume domestic-league data; teams changing competition across a season break are treated as promoted.",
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


def main() -> int:
    """Run training and fail the CLI when no deployable bundle is produced."""
    return 0 if train_outcome_model() is not None else 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    # `python -m models.train` executes this file as `__main__`. Pickling a bundle from
    # here would record `__main__.ModelBundle`, which no other process can import, so
    # every later load failed. Delegate to the importable module so artifacts reference
    # `models.train` instead.
    from models.train import main as importable_main

    raise SystemExit(importable_main())
