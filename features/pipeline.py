from __future__ import annotations

import logging
from collections import defaultdict, deque
from collections.abc import Iterable
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text

from config.settings import MAX_FEATURE_HISTORY_MATCHES, MAX_PREDICTION_BATCH_SIZE
from db.database import Database

logger = logging.getLogger(__name__)

VALID_WINNERS = {"HOME_TEAM", "AWAY_TEAM", "DRAW"}
CANONICAL_REQUIRED = {
    "source",
    "match_id",
    "utc_date",
    "home_team_name",
    "away_team_name",
    "status",
}


class FeatureHistoryLimitExceeded(RuntimeError):
    """Raised when live inference cannot safely rebuild complete temporal state."""


class FeaturePipeline:
    """Build deterministic, as-of feature frames from match histories."""

    def __init__(self, db: Database | None = None):
        self.db = db if db is not None else Database()

    def load_finished_matches(
        self, limit: int | None = None, *, as_of: datetime | None = None
    ) -> pd.DataFrame:
        """Load completed matches available strictly before an explicit as-of boundary."""
        if limit is not None and limit < 1:
            raise ValueError("limit must be positive")
        cutoff = as_of or datetime.now(timezone.utc)
        if cutoff.tzinfo is None:
            raise ValueError("as_of must include an explicit timezone")
        query = """
            SELECT * FROM matches
            WHERE status = 'FINISHED' AND datetime(utc_date) < datetime(:as_of)
            ORDER BY utc_date ASC
        """
        if limit is not None:
            query = """
                SELECT * FROM (
                    SELECT * FROM matches
                    WHERE status = 'FINISHED' AND datetime(utc_date) < datetime(:as_of)
                    ORDER BY utc_date DESC, match_id DESC
                    LIMIT :limit
                ) AS recent_matches
                ORDER BY utc_date ASC, match_id ASC
            """
        with self.db.engine.connect() as conn:
            params: dict[str, object] = {"as_of": cutoff.astimezone(timezone.utc).isoformat()}
            if limit is not None:
                params["limit"] = limit
            df = pd.read_sql(text(query), conn, params=params)
        return self.canonicalize_matches(df, finished_only=True)

    def count_finished_matches(self, *, as_of: datetime | None = None) -> int:
        """Count completed matches available before the live as-of boundary."""
        cutoff = as_of or datetime.now(timezone.utc)
        if cutoff.tzinfo is None:
            raise ValueError("as_of must include an explicit timezone")
        with self.db.engine.connect() as conn:
            return int(
                conn.execute(
                    text(
                        "SELECT COUNT(*) FROM matches WHERE status = 'FINISHED' "
                        "AND datetime(utc_date) < datetime(:as_of)"
                    ),
                    {"as_of": cutoff.astimezone(timezone.utc).isoformat()},
                ).scalar_one()
            )

    @staticmethod
    def canonicalize_matches(df: pd.DataFrame, *, finished_only: bool = False) -> pd.DataFrame:
        """Validate row identity and return stable UTC chronological ordering."""
        missing = sorted(CANONICAL_REQUIRED - set(df.columns))
        if missing:
            raise ValueError(f"missing canonical match columns: {missing}")

        result = df.copy()
        if finished_only:
            result = result.loc[result["status"].eq("FINISHED")].copy()
        if result.empty:
            return result

        identity_missing = result[["source", "match_id"]].isna().any(axis=1)
        if identity_missing.any():
            raise ValueError("source and match_id are required for every modeling row")
        result["row_key"] = result["source"].astype(str) + ":" + result["match_id"].astype(str)
        duplicates = result.loc[result["row_key"].duplicated(keep=False), "row_key"].unique()
        if len(duplicates):
            raise ValueError(f"duplicate row_key values: {sorted(duplicates)!r}")

        raw_timestamps = result["utc_date"]
        for value in raw_timestamps:
            if pd.Timestamp(value).tzinfo is None:
                raise ValueError("kickoff timestamps require an explicit timezone")
        result["utc_date"] = pd.to_datetime(raw_timestamps, utc=True, errors="raise")
        if result[["home_team_name", "away_team_name", "utc_date"]].isna().any().any():
            raise ValueError("team names and kickoff timestamps cannot be missing")

        for column in ("competition_id", "season"):
            if column not in result:
                result[column] = pd.NA
        result = result.sort_values(
            ["utc_date", "competition_id", "row_key"], kind="mergesort", na_position="last"
        ).reset_index(drop=True)

        if finished_only:
            FeaturePipeline._validate_finished_results(result)
        return result

    @staticmethod
    def _validate_finished_results(df: pd.DataFrame) -> None:
        required = {"winner", "home_goals_ft", "away_goals_ft"}
        missing = sorted(required - set(df.columns))
        if missing:
            raise ValueError(f"missing finished-result columns: {missing}")
        invalid = ~df["winner"].isin(VALID_WINNERS) | df[
            ["home_goals_ft", "away_goals_ft"]
        ].isna().any(axis=1)
        if invalid.any():
            raise ValueError("finished rows require goals and a valid winner")
        derived = np.select(
            [df["home_goals_ft"] > df["away_goals_ft"], df["home_goals_ft"] < df["away_goals_ft"]],
            ["HOME_TEAM", "AWAY_TEAM"],
            default="DRAW",
        )
        if not np.array_equal(derived, df["winner"].to_numpy()):
            raise ValueError("winner conflicts with full-time goals")

    @staticmethod
    def _points(winner: str, *, home: bool) -> float:
        if winner == "DRAW":
            return 1.0
        return 3.0 if (winner == "HOME_TEAM") == home else 0.0

    @staticmethod
    def _summary(history: Iterable[dict[str, float]]) -> dict[str, float]:
        rows = list(history)
        if not rows:
            return {
                "rolling_points": np.nan,
                "rolling_gf": np.nan,
                "rolling_ga": np.nan,
                "rolling_gd": np.nan,
                "rolling_ppg": np.nan,
                "rolling_cs": np.nan,
                "rolling_btts": np.nan,
                "history_count": 0.0,
            }
        points = sum(row["points"] for row in rows)
        goals_for = sum(row["gf"] for row in rows)
        goals_against = sum(row["ga"] for row in rows)
        count = float(len(rows))
        return {
            "rolling_points": points,
            "rolling_gf": goals_for,
            "rolling_ga": goals_against,
            "rolling_gd": goals_for - goals_against,
            "rolling_ppg": points / count,
            "rolling_cs": 100.0 * sum(row["ga"] == 0 for row in rows) / count,
            "rolling_btts": sum(row["gf"] > 0 and row["ga"] > 0 for row in rows) / count,
            "history_count": count,
        }

    def compute_rolling_stats(self, df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
        """Compute all-form, venue-form, and rest features from prior matches only."""
        frame = self.canonicalize_matches(df)
        histories: dict[str, deque[dict[str, float]]] = defaultdict(lambda: deque(maxlen=window))
        venue_histories: dict[tuple[str, str], deque[float]] = defaultdict(
            lambda: deque(maxlen=window)
        )
        last_kickoff: dict[str, pd.Timestamp] = {}
        features: dict[str, dict[str, float]] = {}

        for kickoff, batch in frame.groupby("utc_date", sort=True):
            for row in batch.to_dict("records"):
                feature_row: dict[str, float] = {}
                for side, venue in (("home", "home"), ("away", "away")):
                    team = str(row[f"{side}_team_name"])
                    for name, value in self._summary(histories[team]).items():
                        feature_row[f"{side}_{name}"] = value
                    prior_kickoff = last_kickoff.get(team)
                    feature_row[f"{side}_days_rest"] = (
                        float((kickoff - prior_kickoff).total_seconds() / 86400)
                        if prior_kickoff is not None
                        else np.nan
                    )
                    feature_row[f"{side}_rest_missing"] = float(prior_kickoff is None)
                    venue_points = venue_histories[(team, venue)]
                    feature_row[f"{side}_{venue}_form"] = (
                        float(np.mean(venue_points)) if venue_points else np.nan
                    )
                    feature_row[f"{side}_{venue}_count"] = float(len(venue_points))
                features[row["row_key"]] = feature_row

            for row in batch.to_dict("records"):
                if not self._has_finished_result(row):
                    continue
                for side, other_side, venue, is_home in (
                    ("home", "away", "home", True),
                    ("away", "home", "away", False),
                ):
                    team = str(row[f"{side}_team_name"])
                    points = self._points(str(row["winner"]), home=is_home)
                    event = {
                        "points": points,
                        "gf": float(row[f"{side}_goals_ft"]),
                        "ga": float(row[f"{other_side}_goals_ft"]),
                    }
                    histories[team].append(event)
                    venue_histories[(team, venue)].append(points)
                    last_kickoff[team] = kickoff

        feature_df = pd.DataFrame.from_dict(features, orient="index")
        feature_df.index.name = "row_key"
        return frame.merge(
            feature_df.reset_index(), on="row_key", how="left", validate="one_to_one"
        )

    @staticmethod
    def _has_finished_result(row: dict[str, Any]) -> bool:
        return (
            row.get("status") == "FINISHED"
            and row.get("winner") in VALID_WINNERS
            and pd.notna(row.get("home_goals_ft"))
            and pd.notna(row.get("away_goals_ft"))
        )

    def compute_h2h_stats(self, df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
        """Compute oriented head-to-head features from earlier kickoffs only."""
        frame = self.canonicalize_matches(df)
        histories: dict[tuple[str, str], deque[dict[str, Any]]] = defaultdict(
            lambda: deque(maxlen=window)
        )
        features: dict[str, dict[str, float]] = {}

        for _kickoff, batch in frame.groupby("utc_date", sort=True):
            for row in batch.to_dict("records"):
                home = str(row["home_team_name"])
                away = str(row["away_team_name"])
                prior = histories[self._pair_key(home, away)]
                home_points = 0.0
                away_points = 0.0
                draws = 0
                for event in prior:
                    home_points += self._points_for_team(event, home)
                    away_points += self._points_for_team(event, away)
                    draws += event["winner"] == "DRAW"
                count = len(prior)
                features[row["row_key"]] = {
                    "home_h2h_points": home_points if count else np.nan,
                    "away_h2h_points": away_points if count else np.nan,
                    "h2h_draws": draws / count if count else np.nan,
                    "h2h_count": float(count),
                }
            for row in batch.to_dict("records"):
                if self._has_finished_result(row):
                    pair = self._pair_key(str(row["home_team_name"]), str(row["away_team_name"]))
                    histories[pair].append(row)

        feature_df = pd.DataFrame.from_dict(features, orient="index")
        feature_df.index.name = "row_key"
        new_columns = list(next(iter(features.values()))) if features else []
        return frame.drop(columns=new_columns, errors="ignore").merge(
            feature_df.reset_index(), on="row_key", how="left", validate="one_to_one"
        )

    def _points_for_team(self, event: dict[str, Any], team: str) -> float:
        return self._points(str(event["winner"]), home=str(event["home_team_name"]) == team)

    @staticmethod
    def _pair_key(first: str, second: str) -> tuple[str, str]:
        return (first, second) if first <= second else (second, first)

    def compute_elo_ratings(
        self, df: pd.DataFrame, k_factor: int = 20, initial_elo: float = 1500.0
    ) -> pd.DataFrame:
        """Emit pre-match Elo and apply simultaneous updates once per finished match."""
        frame = self.canonicalize_matches(df)
        ratings: dict[str, float] = defaultdict(lambda: initial_elo)
        features: dict[str, dict[str, float]] = {}

        for _kickoff, batch in frame.groupby("utc_date", sort=True):
            deltas: dict[str, float] = defaultdict(float)
            for row in batch.to_dict("records"):
                home = str(row["home_team_name"])
                away = str(row["away_team_name"])
                home_elo = ratings[home]
                away_elo = ratings[away]
                features[row["row_key"]] = {
                    "home_elo": home_elo,
                    "away_elo": away_elo,
                    "elo_diff": home_elo - away_elo,
                }
                if not self._has_finished_result(row):
                    continue
                expected_home = 1.0 / (1.0 + 10 ** ((away_elo - home_elo) / 400.0))
                actual_home = {"HOME_TEAM": 1.0, "DRAW": 0.5, "AWAY_TEAM": 0.0}[str(row["winner"])]
                delta = k_factor * (actual_home - expected_home)
                deltas[home] += delta
                deltas[away] -= delta
            for team, delta in deltas.items():
                ratings[team] += delta

        feature_df = pd.DataFrame.from_dict(features, orient="index")
        feature_df.index.name = "row_key"
        return frame.drop(columns=["home_elo", "away_elo", "elo_diff"], errors="ignore").merge(
            feature_df.reset_index(), on="row_key", how="left", validate="one_to_one"
        )

    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run the shared pure temporal feature path."""
        featured = self.compute_rolling_stats(df, window=5)
        featured = self.compute_h2h_stats(featured, window=5)
        return self.compute_elo_ratings(featured, k_factor=20, initial_elo=1500.0)

    def build_dataset(self) -> pd.DataFrame:
        """Build the historical modeling frame without non-as-of snapshot features."""
        matches = self.load_finished_matches()
        if matches.empty:
            return matches
        return self.build_features(matches)

    def build_fixtures_predict_set(
        self, max_matches: int | None = None, *, as_of: datetime | None = None
    ) -> pd.DataFrame:
        """Build upcoming fixtures using only results available at the as-of boundary."""
        if max_matches is not None and not 1 <= max_matches <= MAX_PREDICTION_BATCH_SIZE:
            raise ValueError(f"max_matches must be between 1 and {MAX_PREDICTION_BATCH_SIZE}")
        cutoff = as_of or datetime.now(timezone.utc)
        if cutoff.tzinfo is None:
            raise ValueError("as_of must include an explicit timezone")
        query = """
            SELECT * FROM matches
            WHERE status IN ('SCHEDULED', 'TIMED')
              AND datetime(utc_date) > datetime(:now)
            ORDER BY utc_date ASC
        """
        params: dict[str, object] = {"now": cutoff.astimezone(timezone.utc).isoformat()}
        if max_matches is not None:
            query += " LIMIT :max_matches"
            params["max_matches"] = max_matches
        with self.db.engine.connect() as conn:
            fixtures = pd.read_sql(text(query), conn, params=params)
        if fixtures.empty:
            return fixtures
        history_count = self.count_finished_matches(as_of=cutoff)
        if history_count > MAX_FEATURE_HISTORY_MATCHES:
            raise FeatureHistoryLimitExceeded(
                f"{history_count} finished matches exceeds the operational ceiling of "
                f"{MAX_FEATURE_HISTORY_MATCHES}; live features require a persisted temporal-state "
                "checkpoint before generation can continue"
            )
        history = self.load_finished_matches(limit=MAX_FEATURE_HISTORY_MATCHES + 1, as_of=cutoff)
        if len(history) > MAX_FEATURE_HISTORY_MATCHES:
            raise FeatureHistoryLimitExceeded(
                f"{len(history)} finished matches exceeds the operational ceiling of "
                f"{MAX_FEATURE_HISTORY_MATCHES}; live features require a persisted temporal-state "
                "checkpoint before generation can continue"
            )
        if history.empty:
            raise ValueError("live feature generation requires finished history for a data cutoff")
        feature_data_cutoff = history["utc_date"].max()
        if feature_data_cutoff >= pd.Timestamp(cutoff):
            raise ValueError("feature data cutoff must be strictly before prediction as_of")
        fixture_kickoffs = pd.to_datetime(fixtures["utc_date"], utc=True, errors="raise")
        if (feature_data_cutoff >= fixture_kickoffs).any():
            raise ValueError("feature data cutoff must be strictly before every fixture kickoff")
        combined = pd.concat(
            [history.drop(columns=["row_key"], errors="ignore"), fixtures], ignore_index=True
        )
        featured = self.build_features(combined)
        result = featured.loc[featured["status"].isin(["SCHEDULED", "TIMED"])].reset_index(
            drop=True
        )
        result["feature_data_cutoff"] = feature_data_cutoff
        return result
