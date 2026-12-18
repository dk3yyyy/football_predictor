from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from features.pipeline import RATING_FEATURES, FeaturePipeline, RatingConfig

TEAMS = ["Alpha", "Bravo", "Charlie", "Delta"]


class _NoDatabase:
    """Pure feature functions must never touch the database."""


def _pipeline() -> FeaturePipeline:
    return FeaturePipeline(_NoDatabase())  # type: ignore[arg-type]


def _match(
    match_id: int,
    kickoff: str,
    home: str,
    away: str,
    home_goals: int | None,
    away_goals: int | None,
    *,
    competition: str = "L1",
) -> dict[str, object]:
    winner: str | None = None
    if home_goals is not None and away_goals is not None:
        winner = (
            "HOME_TEAM"
            if home_goals > away_goals
            else "AWAY_TEAM"
            if home_goals < away_goals
            else "DRAW"
        )
    return {
        "source": "test",
        "match_id": match_id,
        "utc_date": pd.Timestamp(kickoff, tz="UTC"),
        "home_team_name": home,
        "away_team_name": away,
        "status": "SCHEDULED" if winner is None else "FINISHED",
        "home_goals_ft": home_goals,
        "away_goals_ft": away_goals,
        "winner": winner,
        "competition_id": competition,
    }


def _season(start: str, *, first_id: int, teams: list[str] = TEAMS) -> list[dict[str, object]]:
    """Double round robin, one match per day, with deterministic varied scores."""
    rows = []
    day = pd.Timestamp(start, tz="UTC")
    match_id = first_id
    for home in teams:
        for away in teams:
            if home == away:
                continue
            rows.append(
                _match(
                    match_id,
                    day.isoformat(),
                    home,
                    away,
                    (match_id * 7) % 4,
                    (match_id * 3) % 3,
                )
            )
            match_id += 1
            day += pd.Timedelta(days=3)
    return rows


def _features(rows: list[dict[str, object]]) -> pd.DataFrame:
    return _pipeline().compute_team_ratings(pd.DataFrame(rows)).set_index("row_key")


def test_ratings_emit_every_feature_with_neutral_first_match() -> None:
    features = _features(_season("2024-08-01", first_id=1))

    assert set(RATING_FEATURES) <= set(features.columns)
    first = features.loc["test:1"]
    assert first["rating_elo_diff"] == 0.0
    assert first["rating_home_goals"] > first["rating_away_goals"]
    assert math.isnan(first["home_ew_points"])
    assert features[RATING_FEATURES[:5]].notna().all().all()


def test_ratings_never_see_the_current_or_later_results() -> None:
    rows = _season("2024-08-01", first_id=1)
    baseline = _features(rows)
    changed = [dict(row) for row in rows]
    changed[5].update(home_goals_ft=9, away_goals_ft=0, winner="HOME_TEAM")
    for row in changed[6:]:
        row.update(home_goals_ft=0, away_goals_ft=5, winner="AWAY_TEAM")
    altered = _features(changed)

    key = "test:6"
    pd.testing.assert_series_equal(
        baseline.loc[key, RATING_FEATURES], altered.loc[key, RATING_FEATURES]
    )
    pd.testing.assert_frame_equal(
        baseline.loc[[f"test:{i}" for i in range(1, 7)], RATING_FEATURES],
        altered.loc[[f"test:{i}" for i in range(1, 7)], RATING_FEATURES],
    )
    assert not np.allclose(
        baseline.loc["test:7", "rating_home_goals"], altered.loc["test:7", "rating_home_goals"]
    )


def test_simultaneous_kickoffs_do_not_see_each_other() -> None:
    rows = [
        _match(1, "2024-08-01T15:00:00", "Alpha", "Bravo", 1, 1),
        _match(2, "2024-08-08T15:00:00", "Alpha", "Charlie", 5, 0),
        _match(3, "2024-08-08T15:00:00", "Bravo", "Delta", 0, 0),
    ]
    features = _features(rows)
    swapped = [dict(row) for row in rows]
    swapped[1].update(home_goals_ft=0, away_goals_ft=5, winner="AWAY_TEAM")
    altered = _features(swapped)

    pd.testing.assert_series_equal(
        features.loc["test:3", RATING_FEATURES], altered.loc["test:3", RATING_FEATURES]
    )


def test_scheduled_fixtures_receive_features_without_updating_state() -> None:
    history = _season("2024-08-01", first_id=1)
    fixtures = [
        _match(100, "2025-01-10T15:00:00", "Alpha", "Bravo", None, None),
        _match(101, "2025-01-11T15:00:00", "Alpha", "Bravo", None, None),
    ]
    features = _features(history + fixtures)

    assert features.loc["test:100", RATING_FEATURES[:5]].notna().all()
    pd.testing.assert_series_equal(
        features.loc["test:100", RATING_FEATURES],
        features.loc["test:101", RATING_FEATURES],
        check_names=False,
    )


def test_promoted_team_starts_below_the_established_competition_mean() -> None:
    first = _season("2023-08-01", first_id=1)
    promoted_teams = ["Alpha", "Bravo", "Charlie", "Echo"]
    second = _season("2024-08-01", first_id=100, teams=promoted_teams)
    features = _features(first + second)

    newcomer_home = next(row for row in second if row["home_team_name"] == "Echo")
    key = f"test:{newcomer_home['match_id']}"
    row = features.loc[key]
    assert row["rating_elo_diff"] < 0
    without_penalty = (
        _pipeline()
        .compute_team_ratings(
            pd.DataFrame(first + second),
            RatingConfig(promoted_rate_penalty=0.0, promoted_elo_penalty=0.0),
        )
        .set_index("row_key")
        .loc[key]
    )
    assert row["rating_home_goals"] < without_penalty["rating_home_goals"]
    assert row["rating_away_goals"] > without_penalty["rating_away_goals"]
    assert _features(first).loc["test:1", "rating_elo_diff"] == 0.0


def test_first_season_of_a_competition_has_no_promotion_penalty() -> None:
    config = RatingConfig(promoted_elo_penalty=500.0, promoted_rate_penalty=2.0)
    rows = _season("2024-08-01", first_id=1)
    features = _pipeline().compute_team_ratings(pd.DataFrame(rows), config).set_index("row_key")

    assert features["rating_elo_diff"].abs().max() < 200.0
    assert features["rating_home_goals"].between(0.5, 3.0).all()


def test_home_advantage_is_learned_from_results() -> None:
    rows = []
    kickoff = pd.Timestamp("2024-08-01", tz="UTC")
    for match_id in range(1, 201):
        home, away = ("Alpha", "Bravo") if match_id % 2 else ("Bravo", "Alpha")
        rows.append(_match(match_id, kickoff.isoformat(), home, away, 3, 0))
        kickoff += pd.Timedelta(days=1)
    features = _features(rows)

    early = features.loc["test:2", "rating_goal_log_ratio"]
    late = features.loc["test:200", "rating_goal_log_ratio"]
    assert late > early > 0


def test_empty_frame_returns_rating_columns() -> None:
    empty = pd.DataFrame(
        columns=[
            "source",
            "match_id",
            "utc_date",
            "home_team_name",
            "away_team_name",
            "status",
        ]
    )
    result = _pipeline().compute_team_ratings(empty)

    assert result.empty
    assert set(RATING_FEATURES) <= set(result.columns)


def test_build_features_includes_ratings_alongside_existing_features() -> None:
    features = _pipeline().build_features(pd.DataFrame(_season("2024-08-01", first_id=1)))

    for column in ("home_rolling_points", "h2h_count", "elo_diff", *RATING_FEATURES):
        assert column in features.columns


def test_rating_config_is_serializable_for_bundle_metadata() -> None:
    parameters = RatingConfig().as_dict()

    assert parameters["promoted_rate_penalty"] == pytest.approx(0.30)
    assert all(isinstance(value, float) for value in parameters.values())


def _features_by_fixture(rows: list[dict[str, object]]) -> pd.DataFrame:
    result = _pipeline().compute_team_ratings(pd.DataFrame(rows))
    keyed = result.set_index(["utc_date", "home_team_name", "away_team_name"])
    return keyed[RATING_FEATURES].sort_index()


def _with_match_ids(rows: list[dict[str, object]], order: list[int]) -> list[dict[str, object]]:
    """Same matches, different match ids: canonical row order inside a kickoff follows ids."""
    relabelled = [dict(row) for row in rows]
    for new_id, index in enumerate(order, start=1):
        relabelled[index]["match_id"] = new_id
    return relabelled


def test_same_kickoff_entries_do_not_depend_on_row_order() -> None:
    """Two promoted teams and four season-break regressions share one kickoff."""
    established = ["Alpha", "Bravo", "Charlie", "Delta"]
    rows = _season("2022-06-01T14:00:00", first_id=1, teams=established)
    rows += _season("2023-01-01T14:00:00", first_id=50, teams=established)
    opener = "2023-08-01T14:00:00"
    rows += [
        _match(100, opener, "Echo", "Alpha", 1, 2),
        _match(101, opener, "Foxtrot", "Bravo", 0, 0),
        _match(102, opener, "Charlie", "Delta", 3, 1),
    ]
    rows += _season(
        "2023-08-15T14:00:00", first_id=200, teams=["Alpha", "Bravo", "Charlie", "Echo", "Foxtrot"]
    )
    forward = _features_by_fixture(_with_match_ids(rows, list(range(len(rows)))))
    backward = _features_by_fixture(_with_match_ids(rows, list(reversed(range(len(rows))))))

    pd.testing.assert_frame_equal(forward, backward, check_exact=True)


def _round_robin_rounds(teams: list[str]) -> list[list[tuple[str, str]]]:
    """Disjoint pairings per round (circle method) for an even number of teams."""
    rotation = list(teams)
    rounds: list[list[tuple[str, str]]] = []
    for round_index in range(len(rotation) - 1):
        pairs = []
        for slot in range(len(rotation) // 2):
            home, away = rotation[slot], rotation[-1 - slot]
            if (round_index + slot) % 2:
                home, away = away, home
            pairs.append((home, away))
        rounds.append(pairs)
        rotation = [rotation[0], rotation[-1], *rotation[1:-1]]
    return rounds


def test_ratings_are_invariant_to_random_permutations_of_match_ids() -> None:
    rng = np.random.default_rng(11)
    teams = [f"Team {index}" for index in range(8)]
    rows: list[dict[str, object]] = []
    match_id = 1

    def add_season(start: str, season_teams: list[str], *, rounds: int = 10) -> None:
        nonlocal match_id
        schedule = _round_robin_rounds(season_teams)
        kickoff = pd.Timestamp(start, tz="UTC")
        for round_index in range(rounds):
            for home, away in schedule[round_index % len(schedule)]:
                rows.append(
                    _match(
                        match_id,
                        kickoff.isoformat(),
                        home,
                        away,
                        int(rng.poisson(1.5)),
                        int(rng.poisson(1.1)),
                    )
                )
                match_id += 1
            kickoff += pd.Timedelta(days=7)

    add_season("2022-08-06", teams[:6])
    add_season("2023-03-04", teams[:6])
    add_season("2023-08-05", teams[2:])
    add_season("2024-08-03", teams)

    reference = _features_by_fixture(rows)
    for _ in range(3):
        shuffled = _features_by_fixture(_with_match_ids(rows, list(rng.permutation(len(rows)))))
        pd.testing.assert_frame_equal(reference, shuffled, check_exact=True)
