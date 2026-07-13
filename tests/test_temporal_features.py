from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

import features.pipeline as pipeline_module
from db.database import Database
from db.migrations import migrate_database
from features.pipeline import FeaturePipeline


def _freeze_pipeline_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            fixed = cls(2026, 1, 1, tzinfo=timezone.utc)
            return fixed if tz is not None else fixed.replace(tzinfo=None)

    monkeypatch.setattr(pipeline_module, "datetime", FixedDatetime)


def _matches() -> pd.DataFrame:
    rows = [
        (1, "2024-01-01T15:00:00Z", "A", "B", 2, 0, "HOME_TEAM"),
        (2, "2024-01-04T15:00:00Z", "C", "A", 1, 1, "DRAW"),
        (3, "2024-01-08T15:00:00Z", "A", "C", 0, 1, "AWAY_TEAM"),
        (4, "2024-01-12T15:00:00Z", "B", "A", 0, 3, "AWAY_TEAM"),
        (5, "2024-01-16T15:00:00Z", "A", "B", 4, 2, "HOME_TEAM"),
        (6, "2024-01-20T15:00:00Z", "C", "A", 2, 0, "HOME_TEAM"),
        (7, "2024-01-24T15:00:00Z", "A", "C", 1, 1, "DRAW"),
    ]
    return pd.DataFrame(
        [
            {
                "source": "test",
                "match_id": match_id,
                "competition_id": 1,
                "season": 2024,
                "utc_date": kickoff,
                "status": "FINISHED",
                "home_team_name": home,
                "away_team_name": away,
                "home_goals_ft": home_goals,
                "away_goals_ft": away_goals,
                "winner": winner,
            }
            for match_id, kickoff, home, away, home_goals, away_goals, winner in rows
        ]
    )


def _pipeline() -> FeaturePipeline:
    return FeaturePipeline.__new__(FeaturePipeline)


def _feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    pipeline = _pipeline()
    canonical = pipeline.canonicalize_matches(frame)
    featured = pipeline.compute_rolling_stats(canonical, window=5)
    featured = pipeline.compute_h2h_stats(featured, window=5)
    return pipeline.compute_elo_ratings(featured, k_factor=20, initial_elo=1500.0)


def _family_features(frame: pd.DataFrame, family: str) -> pd.DataFrame:
    pipeline = _pipeline()
    canonical = pipeline.canonicalize_matches(frame)
    if family in {"rolling_form", "rest"}:
        featured = pipeline.compute_rolling_stats(canonical, window=5)
    elif family == "head_to_head":
        featured = pipeline.compute_h2h_stats(canonical, window=5)
    elif family == "elo":
        featured = pipeline.compute_elo_ratings(canonical, k_factor=20, initial_elo=1500.0)
    else:
        raise AssertionError(f"unknown temporal feature family: {family}")

    if family == "rolling_form":
        columns = [
            column
            for column in featured.columns
            if column.startswith(("home_rolling_", "away_rolling_", "home_home_", "away_away_"))
            or column in {"home_history_count", "away_history_count"}
        ]
    elif family == "rest":
        columns = [
            "home_days_rest",
            "home_rest_missing",
            "away_days_rest",
            "away_rest_missing",
        ]
    elif family == "head_to_head":
        columns = ["home_h2h_points", "away_h2h_points", "h2h_draws", "h2h_count"]
    else:
        columns = ["home_elo", "away_elo", "elo_diff"]
    return featured.set_index("row_key")[columns].sort_index()


def test_canonical_contract_sorts_stably_and_rejects_duplicate_row_keys() -> None:
    pipeline = _pipeline()
    shuffled = _matches().sample(frac=1, random_state=7)

    canonical = pipeline.canonicalize_matches(shuffled)

    assert canonical["match_id"].tolist() == list(range(1, 8))
    assert canonical["row_key"].tolist() == [f"test:{value}" for value in range(1, 8)]
    duplicate = pd.concat([shuffled, shuffled.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate row_key"):
        pipeline.canonicalize_matches(duplicate)


def test_form_features_use_only_strictly_prior_matches() -> None:
    original = _feature_frame(_matches())
    mutated = _matches()
    mutated.loc[mutated["match_id"] >= 5, ["home_goals_ft", "away_goals_ft", "winner"]] = [
        99,
        0,
        "HOME_TEAM",
    ]
    changed = _feature_frame(mutated)

    feature_columns = [
        column
        for column in original.columns
        if column.startswith(("home_rolling_", "away_rolling_", "home_home_", "away_away_"))
        or column in {"home_days_rest", "away_days_rest", "home_h2h_points", "away_h2h_points"}
    ]
    pd.testing.assert_series_equal(
        original.loc[original["match_id"] == 5, feature_columns].iloc[0],
        changed.loc[changed["match_id"] == 5, feature_columns].iloc[0],
        check_names=False,
    )
    before_future = original.loc[original["match_id"] <= 5, feature_columns].reset_index(drop=True)
    after_future = changed.loc[changed["match_id"] <= 5, feature_columns].reset_index(drop=True)
    pd.testing.assert_frame_equal(before_future, after_future)


@pytest.mark.parametrize("family", ["rolling_form", "rest", "head_to_head", "elo"])
def test_each_temporal_feature_family_is_keyed_and_causal(family: str) -> None:
    matches = _matches()
    baseline = _family_features(matches, family)

    shuffled = _family_features(matches.sample(frac=1, random_state=23), family)
    pd.testing.assert_frame_equal(baseline, shuffled)

    for position, row in matches.iterrows():
        changed = matches.copy()
        replacement = (1, 1, "DRAW") if row["winner"] != "DRAW" else (3, 0, "HOME_TEAM")
        changed.loc[position, ["home_goals_ft", "away_goals_ft", "winner"]] = replacement
        changed_features = _family_features(changed, family)
        key = f"test:{row['match_id']}"
        pd.testing.assert_series_equal(
            baseline.loc[key], changed_features.loc[key], check_names=False
        )

    prior_keys = [f"test:{match_id}" for match_id in range(1, 6)]
    without_future = _family_features(matches.loc[matches["match_id"] <= 5], family)
    future_changed = matches.copy()
    future_changed.loc[
        future_changed["match_id"] > 5, ["home_goals_ft", "away_goals_ft", "winner"]
    ] = [9, 0, "HOME_TEAM"]
    mutated_future = _family_features(future_changed, family)
    pd.testing.assert_frame_equal(baseline.loc[prior_keys], without_future.loc[prior_keys])
    pd.testing.assert_frame_equal(baseline.loc[prior_keys], mutated_future.loc[prior_keys])


@pytest.mark.parametrize("family", ["rolling_form", "rest", "head_to_head", "elo"])
def test_same_timestamp_matches_share_one_pre_timestamp_state(family: str) -> None:
    tied = _matches().iloc[:3].copy()
    tied.loc[tied["match_id"].isin([2, 3]), "utc_date"] = "2024-01-08T15:00:00Z"
    tied_keys = ["test:2", "test:3"]
    baseline = _family_features(tied, family)

    permuted = _family_features(tied.iloc[[2, 0, 1]], family)
    pd.testing.assert_frame_equal(baseline.loc[tied_keys], permuted.loc[tied_keys])

    changed = tied.copy()
    changed.loc[changed["match_id"] == 2, ["home_goals_ft", "away_goals_ft", "winner"]] = [
        4,
        0,
        "HOME_TEAM",
    ]
    changed.loc[changed["match_id"] == 3, ["home_goals_ft", "away_goals_ft", "winner"]] = [
        0,
        5,
        "AWAY_TEAM",
    ]
    changed_features = _family_features(changed, family)
    pd.testing.assert_frame_equal(baseline.loc[tied_keys], changed_features.loc[tied_keys])

    if family == "rolling_form":
        assert baseline.loc["test:2", "away_history_count"] == 1
        assert baseline.loc["test:3", "home_history_count"] == 1
    elif family == "rest":
        assert baseline.loc["test:2", "away_days_rest"] == 7
        assert baseline.loc["test:3", "home_days_rest"] == 7
    elif family == "head_to_head":
        assert baseline.loc[tied_keys, "h2h_count"].tolist() == [0, 0]
    else:
        assert baseline.loc["test:2", "away_elo"] == 1510
        assert baseline.loc["test:3", "home_elo"] == 1510


def test_rest_and_venue_form_have_explicit_prior_history() -> None:
    featured = _feature_frame(_matches())
    match_three = featured.loc[featured["match_id"] == 3].iloc[0]
    match_five = featured.loc[featured["match_id"] == 5].iloc[0]

    assert match_three["home_days_rest"] == 4
    assert match_three["home_rest_missing"] == 0
    assert match_five["home_home_count"] == 2
    assert match_five["home_home_form"] == pytest.approx(1.5)
    assert featured.iloc[0]["home_rest_missing"] == 1


def test_elo_updates_once_from_shared_pre_match_state_and_is_order_invariant() -> None:
    frame = _matches().iloc[:3].copy()
    frame.loc[frame["match_id"] <= 2, "utc_date"] = "2024-01-01T15:00:00Z"
    pipeline = _pipeline()

    first = pipeline.compute_elo_ratings(pipeline.canonicalize_matches(frame), k_factor=20)
    second = pipeline.compute_elo_ratings(
        pipeline.canonicalize_matches(frame.iloc[::-1]), k_factor=20
    )

    keyed = ["row_key", "home_elo", "away_elo", "elo_diff"]
    pd.testing.assert_frame_equal(
        first[keyed].sort_values("row_key").reset_index(drop=True),
        second[keyed].sort_values("row_key").reset_index(drop=True),
    )
    assert first["home_elo"].tolist() == [1500.0, 1500.0, 1510.0]
    assert first["away_elo"].tolist() == [1500.0, 1500.0, 1500.0]


def test_finished_match_limit_keeps_most_recent_history_in_chronological_order(
    tmp_path: Path,
) -> None:
    url = f"sqlite:///{tmp_path / 'bounded-history.db'}"
    migrate_database(url)
    database = Database(url)
    database.upsert_matches(_matches().iloc[:3].to_dict("records"))

    matches = FeaturePipeline(database).load_finished_matches(limit=2)

    assert matches["match_id"].tolist() == [2, 3]


def test_fixture_feature_generation_loads_complete_history_below_operational_ceiling(
    tmp_path: Path, monkeypatch
) -> None:
    _freeze_pipeline_clock(monkeypatch)
    url = f"sqlite:///{tmp_path / 'fixture-history-bound.db'}"
    migrate_database(url)
    database = Database(url)
    database.upsert_matches(_matches().iloc[:2].to_dict("records"))
    database.upsert_matches(
        [
            {
                "match_id": 98,
                "source": "test",
                "utc_date": "2020-09-01T15:00:00Z",
                "status": "SCHEDULED",
                "home_team_name": "A",
                "away_team_name": "B",
            },
            {
                "match_id": 99,
                "source": "test",
                "utc_date": "2026-09-01T15:00:00Z",
                "status": "SCHEDULED",
                "home_team_name": "A",
                "away_team_name": "B",
            },
        ]
    )
    pipeline = FeaturePipeline(database)
    observed_limits: list[int | None] = []
    observed_match_ids: list[int] = []
    original_load_finished_matches = pipeline.load_finished_matches

    def load_finished_matches(
        limit: int | None = None, *, as_of: datetime | None = None
    ) -> pd.DataFrame:
        observed_limits.append(limit)
        return original_load_finished_matches(limit, as_of=as_of)

    def build_features(frame: pd.DataFrame) -> pd.DataFrame:
        observed_match_ids.extend(frame["match_id"].tolist())
        return frame

    monkeypatch.setattr(pipeline, "load_finished_matches", load_finished_matches)
    monkeypatch.setattr(pipeline, "build_features", build_features)

    fixtures = pipeline.build_fixtures_predict_set(max_matches=1)

    assert fixtures["match_id"].tolist() == [99]
    assert observed_limits == [pipeline_module.MAX_FEATURE_HISTORY_MATCHES + 1]
    assert observed_match_ids == [1, 2, 99]


def test_live_fixture_features_exclude_finished_results_not_available_as_of_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _freeze_pipeline_clock(monkeypatch)
    url = f"sqlite:///{tmp_path / 'future-finished-label.db'}"
    migrate_database(url)
    database = Database(url)
    future_finished = _matches().iloc[1].to_dict()
    future_finished.update(match_id=2, utc_date="2026-02-01T15:00:00Z")
    database.upsert_matches([_matches().iloc[0].to_dict(), future_finished])
    database.upsert_matches(
        [
            {
                "match_id": 99,
                "source": "test",
                "utc_date": "2026-09-01T15:00:00Z",
                "status": "SCHEDULED",
                "home_team_name": "A",
                "away_team_name": "B",
            }
        ]
    )
    observed_match_ids: list[int] = []
    pipeline = FeaturePipeline(database)

    def build_features(frame: pd.DataFrame) -> pd.DataFrame:
        observed_match_ids.extend(frame["match_id"].tolist())
        return frame

    monkeypatch.setattr(pipeline, "build_features", build_features)

    fixtures = pipeline.build_fixtures_predict_set(max_matches=1)

    assert observed_match_ids == [1, 99]
    assert fixtures.iloc[0]["feature_data_cutoff"] == pd.Timestamp("2024-01-01T15:00:00Z")


def test_fixture_feature_generation_refuses_history_above_operational_ceiling(
    tmp_path: Path, monkeypatch
) -> None:
    _freeze_pipeline_clock(monkeypatch)
    url = f"sqlite:///{tmp_path / 'oversized-fixture-history.db'}"
    migrate_database(url)
    database = Database(url)
    database.upsert_matches(_matches().iloc[:3].to_dict("records"))
    database.upsert_matches(
        [
            {
                "match_id": 99,
                "source": "test",
                "utc_date": "2026-09-01T15:00:00Z",
                "status": "SCHEDULED",
                "home_team_name": "A",
                "away_team_name": "B",
            }
        ]
    )
    pipeline = FeaturePipeline(database)
    monkeypatch.setattr(pipeline_module, "MAX_FEATURE_HISTORY_MATCHES", 2)
    monkeypatch.setattr(
        pipeline,
        "build_features",
        lambda _frame: pytest.fail("feature work must not start for oversized history"),
    )

    with pytest.raises(
        RuntimeError, match="3 finished matches exceeds the operational ceiling of 2"
    ):
        pipeline.build_fixtures_predict_set(max_matches=1)
