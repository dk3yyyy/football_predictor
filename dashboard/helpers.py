from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sqlalchemy import Engine, create_engine, inspect, text
from sqlalchemy.exc import SQLAlchemyError

from db.database import LIVE_PREDICTION_CHRONOLOGY_SQL

VALID_RUN_KINDS = ("live", "backtest", "demo")
OUTCOME_LABELS = {
    "HOME_TEAM": "Home",
    "DRAW": "Draw",
    "AWAY_TEAM": "Away",
    "HOME": "Home",
    "AWAY": "Away",
}
METRIC_EXPLANATIONS = {
    "Accuracy": "Share of matches where the highest-probability outcome was correct. Higher is better.",
    "Log loss": "Penalizes confident wrong probabilities. Lower is better.",
    "Multiclass Brier": (
        "Mean squared error across Home/Draw/Away probabilities; unscaled range 0–2. "
        "Lower is better."
    ),
    "Majority baseline": "Always predicts the most common outcome in the training window.",
    "Prior-probability baseline": (
        "Assigns the training-window class frequencies to every holdout match."
    ),
    "Calibration": (
        "Asks whether outcomes assigned about 60% probability occur about 60% of the time. "
        "ECE is a summary error; lower is better and small samples are unstable."
    ),
}


@dataclass(frozen=True)
class PredictionScope:
    run_kind: str
    model_name: str
    model_version: str
    artifact_id: str = "artifact-1"

    def __post_init__(self) -> None:
        if self.run_kind not in VALID_RUN_KINDS:
            raise ValueError(f"run_kind must be one of {VALID_RUN_KINDS}")

    @property
    def label(self) -> str:
        kind = {
            "live": "Live monitoring",
            "backtest": "Retrospective backtest rows",
            "demo": "Synthetic demo",
        }[self.run_kind]
        return f"{kind} · {self.model_name} · {self.model_version} · {self.artifact_id[:12]}"


def _prediction_count(database_url: str) -> int:
    engine = create_engine(database_url, future=True)
    try:
        if "predictions_log" not in inspect(engine).get_table_names():
            return 0
        with engine.connect() as connection:
            return int(
                connection.execute(text("SELECT COUNT(*) FROM predictions_log")).scalar_one()
            )
    except SQLAlchemyError:
        return 0
    finally:
        engine.dispose()


def resolve_dashboard_database_url(
    explicit_url: str | None, primary_url: str, demo_url: str
) -> str:
    """Prefer an explicitly configured DB, then real rows, then the offline demo."""
    if explicit_url:
        return explicit_url
    if _prediction_count(primary_url) > 0:
        return primary_url
    if _prediction_count(demo_url) > 0:
        return demo_url
    return primary_url


def list_prediction_scopes(engine: Engine) -> list[PredictionScope]:
    """Return stored, public dashboard scopes without combining their metrics."""
    query = text(
        f"""
        SELECT run_kind, model_name, model_version, artifact_id,
               MAX(COALESCE(created_at, '')) AS latest
        FROM predictions_log
        WHERE run_kind IN ('live', 'backtest', 'demo')
          AND {LIVE_PREDICTION_CHRONOLOGY_SQL}
        GROUP BY run_kind, model_name, model_version, artifact_id
        ORDER BY CASE run_kind WHEN 'live' THEN 0 WHEN 'backtest' THEN 1 ELSE 2 END,
                 latest DESC, model_name, model_version
        """
    )
    with engine.connect() as connection:
        rows = connection.execute(query).mappings().all()
    return [
        PredictionScope(
            run_kind=str(row["run_kind"]),
            model_name=str(row["model_name"]),
            model_version=str(row["model_version"]),
            artifact_id=str(row["artifact_id"]),
        )
        for row in rows
    ]


def load_prediction_rows(
    engine: Engine,
    scope: PredictionScope,
    *,
    evaluated: bool | None = None,
    from_date: str | None = None,
    limit: int | None = 100,
) -> pd.DataFrame:
    """Load one deterministic row per match within one explicit prediction scope."""
    evaluation_filter = ""
    if evaluated is True:
        evaluation_filter = "AND actual_winner IS NOT NULL AND correct IS NOT NULL"
    elif evaluated is False:
        evaluation_filter = "AND actual_winner IS NULL"
    date_filter = "AND date(match_date) >= date(:from_date)" if from_date else ""
    limit_clause = "LIMIT :limit" if limit is not None else ""
    direction = "ASC" if evaluated is False else "DESC"
    query = text(
        f"""
        WITH ranked AS (
            SELECT id, source, match_id, match_date, home_team, away_team, league_key,
                   model_name, model_version, run_kind, run_id, artifact_id,
                   pred_home_win, pred_draw, pred_away_win,
                   pred_home_goals, pred_away_goals,
                   actual_winner, correct, created_at, feature_data_cutoff,
                   ROW_NUMBER() OVER (
                       PARTITION BY source, match_id, model_name, model_version,
                                    run_kind, artifact_id
                       ORDER BY COALESCE(created_at, '') DESC, id DESC
                   ) AS row_number
            FROM predictions_log
            WHERE run_kind = :run_kind
              AND model_name = :model_name
              AND model_version = :model_version
              AND artifact_id = :artifact_id
              AND {LIVE_PREDICTION_CHRONOLOGY_SQL}
        ), selected AS (
            SELECT * FROM ranked
            WHERE row_number = 1
              {evaluation_filter}
              {date_filter}
            ORDER BY datetime(match_date) {direction}, id {direction}
            {limit_clause}
        )
        SELECT * FROM selected ORDER BY datetime(match_date) ASC, id ASC
        """
    )
    params: dict[str, object] = {
        "run_kind": scope.run_kind,
        "model_name": scope.model_name,
        "model_version": scope.model_version,
        "artifact_id": scope.artifact_id,
    }
    if from_date:
        params["from_date"] = from_date
    if limit is not None:
        params["limit"] = limit
    with engine.connect() as connection:
        frame = pd.read_sql(query, connection, params=params)
    if frame.empty:
        return frame
    probabilities = frame[["pred_home_win", "pred_draw", "pred_away_win"]].apply(
        pd.to_numeric, errors="coerce"
    )
    probability_labels = {
        "pred_home_win": "Home",
        "pred_draw": "Draw",
        "pred_away_win": "Away",
    }
    tied = probabilities.eq(probabilities.max(axis=1), axis=0).sum(axis=1) != 1
    frame["predicted_outcome"] = probabilities.idxmax(axis=1).map(probability_labels)
    frame.loc[tied, "predicted_outcome"] = "Abstain"
    frame["top_outcome_probability"] = probabilities.max(axis=1)
    return frame


def load_prediction_metrics(engine: Engine, scope: PredictionScope) -> dict[str, Any]:
    """Summarize completed predictions from exactly one deterministic scope."""
    frame = load_prediction_rows(engine, scope, evaluated=True, limit=None)
    if frame.empty:
        return {
            "sample_count": 0,
            "correct_count": 0,
            "accuracy": None,
            "evaluation_start": None,
            "evaluation_end": None,
            "latest_prediction_at": None,
        }
    correct = pd.to_numeric(frame["correct"], errors="coerce")
    dates = pd.to_datetime(frame["match_date"], utc=True, errors="coerce")
    created = pd.to_datetime(frame["created_at"], utc=True, errors="coerce")
    return {
        "sample_count": len(frame),
        "correct_count": int(correct.fillna(0).sum()),
        "accuracy": float(correct.mean()),
        "evaluation_start": dates.min().isoformat() if dates.notna().any() else None,
        "evaluation_end": dates.max().isoformat() if dates.notna().any() else None,
        "latest_prediction_at": created.max().isoformat() if created.notna().any() else None,
    }


def prepare_performance_series(frame: pd.DataFrame, rolling_window: int = 20) -> pd.DataFrame:
    """Calculate expanding and rolling accuracy only after UTC chronological sorting."""
    result = frame.copy()
    result["match_date"] = pd.to_datetime(result["match_date"], utc=True, errors="coerce")
    sort_columns = ["match_date"] + (["id"] if "id" in result else [])
    result = result.dropna(subset=["match_date"]).sort_values(sort_columns, kind="stable")
    result["correct_int"] = pd.to_numeric(result["correct"], errors="coerce").fillna(0).astype(int)
    result["cumulative_accuracy"] = result["correct_int"].expanding().mean()
    result["rolling_accuracy"] = result["correct_int"].rolling(rolling_window, min_periods=1).mean()
    return result.reset_index(drop=True)


def format_expected_goals(home: object, away: object) -> str:
    try:
        if pd.isna(home) or pd.isna(away):
            return "Not available"
        return f"{float(str(home)):.1f}–{float(str(away)):.1f}"
    except (TypeError, ValueError):
        return "Not available"


def evaluation_status(value: object) -> str:
    """Format nullable correctness without turning missing values into success."""
    if value is None or pd.isna(value):
        return "Not evaluated"
    if value is True or value == 1:
        return "Correct"
    if value is False or value == 0:
        return "Incorrect"
    return "Not evaluated"


def overview_metric_cards(
    scope: PredictionScope,
    metrics: dict[str, Any],
    *,
    upcoming_count: int,
) -> list[tuple[str, int | float | str | None]]:
    """Build context-safe overview cards; backtest rows never become performance evidence."""
    if scope.run_kind == "demo":
        return [
            ("Synthetic forecast rows", upcoming_count),
            ("Model version label", scope.model_version),
        ]
    if scope.run_kind == "backtest":
        return [
            ("Evaluated stored rows (n)", int(metrics.get("sample_count") or 0)),
            ("Unevaluated stored rows (n)", upcoming_count),
        ]
    return [
        ("Evaluated live predictions (n)", int(metrics.get("sample_count") or 0)),
        ("Live accuracy", metrics.get("accuracy")),
        ("Upcoming live forecasts", upcoming_count),
    ]


def available_teams(frame: pd.DataFrame) -> list[str]:
    """Return stable filter options without constructing an Arrow-backed sub-frame."""
    values: set[str] = set()
    for column in ("home_team", "away_team"):
        if column not in frame:
            continue
        values.update(str(value) for value in frame[column].tolist() if pd.notna(value))
    return sorted(values)


def format_utc(value: object, *, date_only: bool = False) -> str:
    parsed = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(parsed):
        return "Not available"
    return parsed.strftime("%Y-%m-%d" if date_only else "%Y-%m-%d %H:%M UTC")


def scope_banner(
    scope: PredictionScope, sample_count: int, start: object = None, end: object = None
) -> str:
    if scope.run_kind == "demo":
        return (
            "SYNTHETIC DEMO · Fictional teams and hand-authored probabilities for interface "
            "testing. Do not interpret these numbers as model performance."
        )
    if scope.run_kind == "backtest":
        return (
            "BACKTEST · Stored retrospective prediction rows. Use the frozen model bundle on the "
            "Evaluation page for the authoritative chronological holdout report."
        )
    if sample_count:
        return (
            f"LIVE · Predictions generated before kickoff with model {scope.model_version}. "
            f"Evaluation covers {sample_count} completed predictions from "
            f"{format_utc(start, date_only=True)} to {format_utc(end, date_only=True)}."
        )
    return (
        f"LIVE · Predictions generated before kickoff with model {scope.model_version}. "
        "No completed live predictions are available for evaluation yet."
    )


def _display_label(label: object) -> str:
    return OUTCOME_LABELS.get(str(label), str(label).replace("_TEAM", "").title())


def _date_part(value: object) -> str:
    if not value:
        return "Not available"
    return str(value)[:10]


def is_synthetic_bundle(metadata: dict[str, Any]) -> bool:
    """Identify explicit and legacy synthetic/demo bundle provenance conservatively."""
    if metadata.get("data_kind") == "synthetic" or metadata.get("data_provenance") in {
        "synthetic",
        "synthetic_fixture",
        "demo",
    }:
        return True
    coverage = metadata.get("data_coverage")
    sources = coverage.get("sources", []) if isinstance(coverage, dict) else []
    labels = [metadata.get("model_name"), metadata.get("model_version"), *sources]
    return any(token in str(label).lower() for label in labels for token in ("synthetic", "demo"))


def build_holdout_report(metadata: dict[str, Any]) -> dict[str, Any]:
    """Normalize only bundle-provided evidence for dashboard presentation."""
    metrics = metadata.get("metrics") or {}
    calibration = metrics.get("calibration") or {}
    uncalibrated = metrics.get("uncalibrated") or {}
    uncalibrated_calibration = uncalibrated.get("calibration") or {}
    boundaries = metadata.get("split_boundaries") or {}
    labels = metadata.get("label_order") or []
    support = metrics.get("class_support") or []
    class_support = {
        _display_label(label): int(count) for label, count in zip(labels, support, strict=False)
    }
    coverage = metadata.get("data_coverage")
    if not coverage:
        sources = metadata.get("data_sources")
        competitions = metadata.get("competitions")
        seasons = metadata.get("seasons")
        if sources or competitions or seasons:
            coverage = {
                "sources": sources or "Not recorded",
                "competitions": competitions or "Not recorded",
                "seasons": seasons or "Not recorded",
            }
        else:
            coverage = "Coverage metadata unavailable"
    return {
        "schema_version": metadata.get("schema_version"),
        "model_name": metadata.get("model_name"),
        "model_version": metadata.get("model_version"),
        "created_at": metadata.get("created_at"),
        "training_cutoff": metadata.get("training_cutoff"),
        "holdout_hash": metadata.get("holdout_row_key_hash"),
        "calibration_method": metadata.get("calibration_method"),
        "sample_count": metrics.get("sample_count"),
        "accuracy_sample_count": metrics.get("accuracy_sample_count"),
        "abstention_count": metrics.get("abstention_count"),
        "accuracy_coverage": metrics.get("accuracy_coverage"),
        "evaluation_window": (
            f"{_date_part(boundaries.get('test_start'))} to "
            f"{_date_part(boundaries.get('test_end'))}"
        ),
        "class_support": class_support,
        "accuracy": metrics.get("accuracy"),
        "log_loss": metrics.get("log_loss"),
        "multiclass_brier": metrics.get("multiclass_brier"),
        "majority_accuracy": metrics.get("majority_accuracy"),
        "majority_accuracy_sample_count": metrics.get("majority_accuracy_sample_count"),
        "prior_log_loss": metrics.get("prior_log_loss"),
        "prior_multiclass_brier": metrics.get(
            "prior_multic_brier", metrics.get("prior_multiclass_brier")
        ),
        "classwise_ece": calibration.get("classwise_ece") or {},
        "maximum_ece": calibration.get("maximum_ece"),
        "uncalibrated_log_loss": uncalibrated.get("log_loss"),
        "uncalibrated_multiclass_brier": uncalibrated.get("multiclass_brier"),
        "uncalibrated_maximum_ece": uncalibrated_calibration.get("maximum_ece"),
        "coverage": coverage,
        "limitations": metadata.get("limitations") or [],
    }
