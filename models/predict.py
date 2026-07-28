import json
import logging
from collections.abc import Callable
from inspect import Parameter, signature
from typing import Any

import numpy as np

from config.settings import MAX_PREDICTION_BATCH_SIZE
from db.database import Database, LeaseFence
from features.pipeline import FeaturePipeline
from models.train import (
    MODEL_BUNDLE_PATH,
    blend_outcome_probabilities,
    load_model_bundle,
    poisson_outcome_probabilities,
)

logger = logging.getLogger(__name__)
PROBABILITY_SUM_TOLERANCE = 1e-6


def _validate_probability_matrix(value: object, expected_rows: int) -> np.ndarray:
    """Fail closed on malformed model output before any forecast payload exists."""
    try:
        probabilities = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("prediction probabilities must be a numeric matrix") from None
    if probabilities.shape != (expected_rows, 3):
        raise ValueError(
            "prediction probability matrix has the wrong shape: "
            f"expected {(expected_rows, 3)}, got {probabilities.shape}"
        )
    if not np.isfinite(probabilities).all():
        raise ValueError("prediction probabilities must be finite")
    if ((probabilities < 0.0) | (probabilities > 1.0)).any():
        raise ValueError("prediction probabilities must be between 0 and 1")
    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
        rtol=0.0,
        atol=PROBABILITY_SUM_TOLERANCE,
    ):
        raise ValueError("prediction probability rows must sum to 1")
    return probabilities


def get_predictions(
    *,
    database: Database | None = None,
    bundle: Any | None = None,
    pipeline: Any | None = None,
    persist: bool = True,
    max_matches: int = MAX_PREDICTION_BATCH_SIZE,
    lease_guard: Callable[[], None] | None = None,
    lease_fence: LeaseFence | None = None,
) -> list[dict]:
    """Generate live predictions with the exact schema and policy stored in the bundle."""
    if not 1 <= max_matches <= MAX_PREDICTION_BATCH_SIZE:
        raise ValueError(f"max_matches must be between 1 and {MAX_PREDICTION_BATCH_SIZE}")
    if bundle is None and not MODEL_BUNDLE_PATH.exists():
        logger.error("Model bundle not found. Run `python -m models.train` first.")
        return []
    resolved_bundle = bundle or load_model_bundle(MODEL_BUNDLE_PATH)
    resolved_database = database or Database()
    resolved_pipeline = pipeline or FeaturePipeline(resolved_database)
    fixture_builder = resolved_pipeline.build_fixtures_predict_set
    builder_parameters = signature(fixture_builder).parameters
    supports_match_bound = "max_matches" in builder_parameters or any(
        parameter.kind is Parameter.VAR_KEYWORD for parameter in builder_parameters.values()
    )
    predict_df = (
        fixture_builder(max_matches=max_matches) if supports_match_bound else fixture_builder()
    )
    if predict_df.empty:
        logger.info("No upcoming matches available.")
        return []
    predict_df = predict_df.head(max_matches)

    missing_features = sorted(set(resolved_bundle.feature_names) - set(predict_df.columns))
    if missing_features:
        raise ValueError(f"fixture feature frame is missing required fields: {missing_features}")
    if "feature_data_cutoff" not in predict_df:
        raise ValueError("fixture feature frame is missing required field: feature_data_cutoff")
    X_base = predict_df[resolved_bundle.feature_names]
    resolved_bundle.validate_base_features(X_base)
    pred_home = resolved_bundle.home_goal_model.predict(X_base)
    pred_away = resolved_bundle.away_goal_model.predict(X_base)
    X_full = X_base.copy()
    X_full["predicted_home_goals"] = pred_home
    X_full["predicted_away_goals"] = pred_away
    X_full["predicted_goal_diff"] = pred_home - pred_away
    if list(X_full.columns) != resolved_bundle.outcome_feature_names:
        raise ValueError("stacked inference schema does not match the model bundle")
    classifier_probabilities = _validate_probability_matrix(
        resolved_bundle.outcome_model.predict_proba(X_full), len(predict_df)
    )
    metadata = resolved_bundle.metadata
    ensemble = metadata.get("probability_ensemble")
    if not isinstance(ensemble, dict):
        raise ValueError("model bundle is missing probability ensemble metadata")
    try:
        poisson_weight = float(ensemble["poisson_weight"])
        poisson_max_goals = int(ensemble["poisson_max_goals"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("model bundle probability ensemble metadata is malformed") from exc
    score_probabilities = poisson_outcome_probabilities(
        pred_home,
        pred_away,
        max_goals=poisson_max_goals,
    )
    probabilities = _validate_probability_matrix(
        blend_outcome_probabilities(
            classifier_probabilities,
            score_probabilities,
            poisson_weight=poisson_weight,
        ),
        len(predict_df),
    )

    predictions = []
    for position, (_, row) in enumerate(predict_df.iterrows()):
        cutoff = row["feature_data_cutoff"]
        if getattr(cutoff, "tzinfo", None) is None:
            raise ValueError("feature_data_cutoff must include an explicit timezone")
        cutoff_iso = cutoff.tz_convert("UTC").isoformat()
        feature_snapshot = X_full.iloc[position].to_dict()
        feature_snapshot["artifact_training_cutoff"] = metadata["training_cutoff"]
        feature_snapshot["artifact_schema_version"] = metadata["schema_version"]
        feature_snapshot["artifact_build_id"] = metadata["build_id"]
        record = {
            "match_id": row["match_id"],
            "source": row["source"],
            "home_team": row["home_team_name"],
            "away_team": row["away_team_name"],
            "match_date": row["utc_date"].isoformat(),
            "league_key": row.get("league_key", "unknown"),
            "model_name": metadata["model_name"],
            "model_version": metadata["model_version"],
            "run_kind": "live",
            "run_id": (
                f"{metadata['model_name']}:{metadata['model_version']}:{metadata['build_id'][:12]}"
            ),
            "artifact_id": metadata["build_id"],
            "feature_data_cutoff": cutoff_iso,
            "pred_away_win": float(probabilities[position][0]),
            "pred_draw": float(probabilities[position][1]),
            "pred_home_win": float(probabilities[position][2]),
            "pred_home_goals": float(pred_home[position]),
            "pred_away_goals": float(pred_away[position]),
            "confidence": float(max(probabilities[position])),
            "features_json": json.dumps(feature_snapshot),
            "actual_winner": None,
            "correct": None,
        }
        predictions.append(record)

    if persist:
        if lease_guard is not None:
            lease_guard()
        if lease_fence is None:
            resolved_database.log_predictions(predictions)
        else:
            resolved_database.log_predictions(predictions, lease_fence=lease_fence)
    for record in predictions:
        logger.info(
            "PREDICT: %s vs %s | Home: %.1f%% | Draw: %.1f%% | Away: %.1f%%",
            record["home_team"],
            record["away_team"],
            record["pred_home_win"] * 100,
            record["pred_draw"] * 100,
            record["pred_away_win"] * 100,
        )
    return predictions


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    get_predictions()
