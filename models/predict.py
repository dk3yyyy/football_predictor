import json
import logging

from db.database import Database
from features.pipeline import FeaturePipeline
from models.train import MODEL_BUNDLE_PATH, load_model_bundle

logger = logging.getLogger(__name__)


def get_predictions() -> list[dict]:
    """Generate live predictions with the exact schema and policy stored in the bundle."""
    if not MODEL_BUNDLE_PATH.exists():
        logger.error("Model bundle not found. Run `python -m models.train` first.")
        return []
    bundle = load_model_bundle(MODEL_BUNDLE_PATH)
    predict_df = FeaturePipeline().build_fixtures_predict_set()
    if predict_df.empty:
        logger.info("No upcoming matches available.")
        return []

    missing_features = sorted(set(bundle.feature_names) - set(predict_df.columns))
    if missing_features:
        raise ValueError(f"fixture feature frame is missing required fields: {missing_features}")
    X_base = predict_df[bundle.feature_names]
    bundle.validate_base_features(X_base)
    pred_home = bundle.home_goal_model.predict(X_base)
    pred_away = bundle.away_goal_model.predict(X_base)
    X_full = X_base.copy()
    X_full["predicted_home_goals"] = pred_home
    X_full["predicted_away_goals"] = pred_away
    X_full["predicted_goal_diff"] = pred_home - pred_away
    if list(X_full.columns) != bundle.outcome_feature_names:
        raise ValueError("stacked inference schema does not match the model bundle")
    probabilities = bundle.outcome_model.predict_proba(X_full)

    metadata = bundle.metadata
    db = Database()
    predictions = []
    for position, (_, row) in enumerate(predict_df.iterrows()):
        feature_snapshot = X_full.iloc[position].to_dict()
        feature_snapshot["artifact_training_cutoff"] = metadata["training_cutoff"]
        feature_snapshot["artifact_schema_version"] = metadata["schema_version"]
        record = {
            "match_id": row["match_id"],
            "home_team": row["home_team_name"],
            "away_team": row["away_team_name"],
            "match_date": row["utc_date"].isoformat(),
            "league_key": row.get("league_key", "unknown"),
            "model_name": metadata["model_name"],
            "model_version": metadata["model_version"],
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
        db.log_prediction(record)
        predictions.append(record)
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
