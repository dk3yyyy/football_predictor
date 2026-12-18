from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation import football_data_uk as fduk
from evaluation import rolling
from evaluation.football_data_uk import SeasonFile

ROOT = Path(__file__).resolve().parents[1]
EVALUATION_DOCS = ROOT / "docs" / "evaluation"

OLD_FORMAT_CSV = """\ufeffDiv,Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR,B365H,B365D,B365A
E0,16/08/14,Arsenal,Crystal Palace,2,1,H,1.25,6.0,13.0
E0,16/08/14,Leicester,Everton,2,2,D,3.2,3.3,2.3
,,,,,,,,,
"""
NEW_FORMAT_CSV = """Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,B365H,B365D,B365A,B365CH,B365CD,B365CA
E0,26/12/2024,12:30,Nott'm Forest,Tottenham,1,0,H,3.0,3.5,2.3,2.9,3.6,2.4
E0,15/03/2025,17:30,Man City,Brighton,2,2,D,1.3,6.0,9.0,,,
"""


def test_season_code_and_url() -> None:
    assert fduk.season_code(2022) == "2223"
    assert fduk.season_code(1999) == "9900"
    assert fduk.season_url("E0", 2024).endswith("/mmz4281/2425/E0.csv")
    with pytest.raises(ValueError):
        fduk.season_url("XX", 2024)
    with pytest.raises(ValueError):
        fduk.season_code(1900)


def test_parse_old_format_defaults_kickoff_and_uses_prematch_prices() -> None:
    frame = fduk.parse_season(OLD_FORMAT_CSV.encode(), league="E0", season=2014)

    assert len(frame) == 2
    # 15:00 UK summer time is 14:00 UTC.
    assert frame.loc[0, "utc_date"] == pd.Timestamp("2014-08-16T14:00:00Z")
    assert frame["winner"].tolist() == ["HOME_TEAM", "DRAW"]
    assert frame["bookmaker_source"].unique().tolist() == ["bet365-prematch"]
    probabilities = frame[["bookmaker_home", "bookmaker_draw", "bookmaker_away"]].to_numpy()
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert frame["match_id"].is_unique
    assert frame["competition_name"].unique().tolist() == ["Premier League"]


def test_parse_new_format_converts_uk_time_and_prefers_closing_prices() -> None:
    frame = fduk.parse_season(NEW_FORMAT_CSV.encode(), league="E0", season=2024)

    # 12:30 UK winter time is 12:30 UTC; 17:30 in March (before the clocks change) is 17:30 UTC.
    assert frame.loc[0, "utc_date"] == pd.Timestamp("2024-12-26T12:30:00Z")
    assert frame.loc[1, "utc_date"] == pd.Timestamp("2025-03-15T17:30:00Z")
    assert frame["bookmaker_source"].unique().tolist() == ["bet365-closing"]
    assert frame.loc[0, "bookmaker_home"] == pytest.approx(
        (1 / 2.9) / (1 / 2.9 + 1 / 3.6 + 1 / 2.4)
    )
    assert frame.loc[1, ["bookmaker_home", "bookmaker_draw", "bookmaker_away"]].isna().all()


def test_parse_rejects_files_without_required_columns() -> None:
    with pytest.raises(ValueError, match="missing columns"):
        fduk.parse_season(b"Div,Date,HomeTeam\nE0,01/01/2020,A\n", league="E0", season=2019)


class _Response:
    def __init__(self, content: bytes):
        self.content = content

    def raise_for_status(self) -> None:
        return None


class _Session:
    def __init__(self, content: bytes):
        self.content = content
        self.calls: list[str] = []

    def get(self, url: str, timeout: float) -> _Response:
        self.calls.append(url)
        return _Response(self.content)


def test_fetch_verifies_pinned_hash_and_caches(tmp_path: Path, monkeypatch) -> None:
    payload = NEW_FORMAT_CSV.encode()
    monkeypatch.setitem(fduk.PINNED_SHA256, ("E0", 2024), fduk._sha256(payload))
    session = _Session(payload)

    first = fduk.fetch_season("E0", 2024, cache_dir=tmp_path, session=session)  # type: ignore[arg-type]
    second = fduk.fetch_season("E0", 2024, cache_dir=tmp_path, session=session)  # type: ignore[arg-type]

    assert first.pinned and second.pinned
    assert first.path.read_bytes() == payload
    assert len(session.calls) == 1


def test_fetch_fails_closed_on_changed_or_unpinned_files(tmp_path: Path, monkeypatch) -> None:
    payload = NEW_FORMAT_CSV.encode()
    monkeypatch.setitem(fduk.PINNED_SHA256, ("E0", 2024), "0" * 64)
    with pytest.raises(fduk.ChecksumMismatch, match="allow-unpinned"):
        fduk.fetch_season("E0", 2024, cache_dir=tmp_path, session=_Session(payload))  # type: ignore[arg-type]
    assert not (tmp_path / "E0_2425.csv").exists()

    revised = fduk.fetch_season(
        "E0",
        2024,
        cache_dir=tmp_path,
        allow_unpinned=True,
        session=_Session(payload),  # type: ignore[arg-type]
    )
    assert not revised.pinned

    monkeypatch.delitem(fduk.PINNED_SHA256, ("E0", 2024))
    with pytest.raises(fduk.ChecksumMismatch, match="no pinned hash"):
        fduk.fetch_season("E0", 2024, cache_dir=tmp_path)


def _synthetic_league(seasons: list[int], *, teams: int = 10, seed: int = 7) -> pd.DataFrame:
    """Double round robins driven by fixed latent strengths, so ratings carry real signal."""
    rng = np.random.default_rng(seed)
    names = [f"Team {index}" for index in range(teams)]
    strength = dict(zip(names, rng.normal(0.0, 0.35, teams), strict=True))
    rows = []
    for season in seasons:
        kickoff = pd.Timestamp(f"{season}-08-10T14:00:00Z")
        for home in names:
            for away in names:
                if home == away:
                    continue
                home_rate = np.exp(0.35 + strength[home] - strength[away])
                away_rate = np.exp(0.10 + strength[away] - strength[home])
                home_goals, away_goals = rng.poisson(home_rate), rng.poisson(away_rate)
                implied = np.array([home_rate, 0.8, away_rate])
                rows.append(
                    {
                        "source": "synthetic",
                        "match_id": f"{season}-{home}-{away}",
                        "utc_date": kickoff,
                        "home_team_name": home,
                        "away_team_name": away,
                        "status": "FINISHED",
                        "home_goals_ft": int(home_goals),
                        "away_goals_ft": int(away_goals),
                        "winner": "HOME_TEAM"
                        if home_goals > away_goals
                        else "AWAY_TEAM"
                        if home_goals < away_goals
                        else "DRAW",
                        "competition_id": "SYN",
                        "competition_name": "Synthetic",
                        "season": season,
                        "bookmaker_source": "synthetic",
                        "bookmaker_home": implied[0] / implied.sum(),
                        "bookmaker_draw": implied[1] / implied.sum(),
                        "bookmaker_away": implied[2] / implied.sum(),
                    }
                )
                kickoff += pd.Timedelta(hours=40)
    return pd.DataFrame(rows)


@pytest.mark.filterwarnings("ignore:The least populated class in y:UserWarning")
def test_rolling_benchmark_runs_the_shared_training_path_offline(tmp_path: Path) -> None:
    seasons = [2019, 2020, 2021, 2022]

    def loader(league, requested, *, cache_dir, allow_unpinned):
        assert requested == seasons
        frame = _synthetic_league(requested)
        files = [
            SeasonFile(
                league, season, f"synthetic://{season}", tmp_path / f"{season}.csv", "a" * 64, True
            )
            for season in requested
        ]
        return frame, files

    config = rolling.BenchmarkConfig(league="E0", history_start=2019, test_seasons=(2021, 2022))
    report = rolling.run_benchmark(config, loader=loader)

    assert [fold["test_season"] for fold in report["folds"]] == ["2021-22", "2022-23"]
    first, second = report["folds"]
    assert first["train_seasons"] == ["2019-20"] and first["calibration_season"] == "2020-21"
    assert second["train_seasons"] == ["2019-20", "2020-21"]
    assert first["train_end"] < first["test_start"]
    for fold in report["folds"]:
        assert fold["test_rows"] == 90
        assert 0.0 < fold["model"]["log_loss"] < fold["model"]["prior_log_loss"] + 0.1
        assert fold["bookmaker"]["sources"] == ["synthetic"]
    assert report["summary"]["total_test_rows"] == 180
    assert report["model_name"] == "temporal-rating-stack"
    assert [source["rows"] for source in report["sources"]] == [90, 90, 90, 90]

    markdown = rolling.render_markdown(report)
    assert "| **Weighted** | 180 |" in markdown
    assert "synthetic://2019" in markdown


def test_benchmark_config_rejects_impossible_folds() -> None:
    with pytest.raises(ValueError):
        rolling.BenchmarkConfig(league="E0", history_start=2021, test_seasons=(2022,))
    with pytest.raises(ValueError):
        rolling.BenchmarkConfig(league="E0", history_start=2019, test_seasons=())
    with pytest.raises(ValueError):
        rolling.BenchmarkConfig(league="E0", history_start=2019, test_seasons=(2022, 2022))
    assert rolling.BenchmarkConfig("E0", 2019, (2022, 2023)).seasons == [
        2019,
        2020,
        2021,
        2022,
        2023,
    ]


def test_evaluate_fold_rejects_calibration_after_test_start() -> None:
    features = pd.DataFrame(
        {
            "season": [2022, 2023, 2023, 2024],
            "utc_date": pd.to_datetime(
                [
                    "2023-05-01T15:00:00Z",
                    "2024-05-01T15:00:00Z",
                    "2025-12-01T15:00:00Z",
                    "2025-04-01T15:00:00Z",
                ],
                utc=True,
            ),
            "row_key": ["train", "calibration", "late-calibration", "test"],
        }
    )
    with pytest.raises(ValueError, match="not strictly chronological"):
        rolling.evaluate_fold(features, test_season=2024, history_start=2019)


def test_cli_writes_json_and_markdown(tmp_path: Path, monkeypatch) -> None:
    def fake_run(config):
        return {
            "generated_at_utc": "2026-01-01T00:00:00+00:00",
            "model_name": "temporal-rating-stack",
            "trainer_version": "4.0.0",
            "league": config.league,
            "league_name": "Premier League",
            "protocol": "protocol",
            "history_start": "2019-20",
            "sources": [],
            "folds": [],
            "summary": {
                "total_test_rows": 0,
                "model": dict.fromkeys(rolling.SUMMARY_METRICS),
                "poisson_only": dict.fromkeys(rolling.SUMMARY_METRICS),
                "bookmaker": dict.fromkeys(rolling.SUMMARY_METRICS),
                "baselines": {
                    "majority_accuracy": None,
                    "prior_log_loss": None,
                    "prior_multiclass_brier": None,
                },
            },
        }

    monkeypatch.setattr(rolling, "run_benchmark", fake_run)
    assert rolling.main(["--test-seasons", "2022", "--output-dir", str(tmp_path)]) == 0

    stem = "e0-rolling-1920-2223"
    assert json.loads((tmp_path / f"{stem}.json").read_text())["league"] == "E0"
    assert "n/a" in (tmp_path / f"{stem}.md").read_text()


def test_checked_in_v4_comparison_is_honest_about_sealed_accuracy() -> None:
    comparison = json.loads((EVALUATION_DOCS / "v4-model-comparison.json").read_text())
    narrative = (EVALUATION_DOCS / "v4-rating-model.md").read_text()
    sealed = comparison["pooled"]["sealed"]
    development = comparison["pooled"]["development"]

    assert comparison["sealed_seasons"] == ["2025-26"]
    assert sealed["rows"] == 1752 and sealed["folds"] == 5
    assert development["rows"] == 5330 and development["folds"] == 15
    assert sealed["candidate"]["log_loss"] < sealed["baseline"]["log_loss"]
    assert sealed["candidate"]["multiclass_brier"] < sealed["baseline"]["multiclass_brier"]
    assert sealed["candidate"]["accuracy"] < sealed["baseline"]["accuracy"] + 0.01
    assert sealed["bookmaker"]["log_loss"] < sealed["candidate"]["log_loss"]
    assert "did not improve top-pick accuracy on unseen data" in narrative
    assert "not competitive with bookmaker" in narrative.lower()
    assert "not evidence of future accuracy or betting profitability" in narrative.lower()


@pytest.mark.parametrize("league", ["e0", "sp1", "i1", "d1", "f1"])
def test_checked_in_league_reports_cover_development_and_sealed_seasons(league: str) -> None:
    report = json.loads(
        (EVALUATION_DOCS / f"{league}-rolling-1920-2223-2324-2425-2526.json").read_text()
    )

    assert [fold["test_season"] for fold in report["folds"]] == [
        "2022-23",
        "2023-24",
        "2024-25",
        "2025-26",
    ]
    assert all(source["pinned"] for source in report["sources"])
    assert len(report["sources"]) == 7
    assert report["summary"]["folds_beating_bookmaker_log_loss"] == 0
    assert report["summary"]["folds_beating_prior_log_loss"] == 4


# The tiny synthetic calibration window has few draws; sklearn warns about its own CV folds.
@pytest.mark.filterwarnings("ignore:The least populated class in y:UserWarning")
def test_default_estimators_train_persist_and_serve_end_to_end(tmp_path: Path) -> None:
    from features.pipeline import RATING_FEATURES, FeaturePipeline
    from models.predict import get_predictions
    from models.train import MODEL_FEATURES, MODEL_NAME, load_model_bundle, train_outcome_model

    matches = _synthetic_league([2019, 2020, 2021])
    features = FeaturePipeline(rolling.Database("sqlite://")).build_features(matches)

    class TrainingPipeline:
        def build_dataset(self) -> pd.DataFrame:
            return features.copy()

    fixture = matches.iloc[[0]].copy()
    fixture["match_id"] = "future"
    fixture["status"] = "SCHEDULED"
    fixture[["home_goals_ft", "away_goals_ft", "winner"]] = None
    fixture["utc_date"] = matches["utc_date"].max() + pd.Timedelta(days=30)

    class ServingPipeline:
        def build_fixtures_predict_set(self, max_matches: int = 1) -> pd.DataFrame:
            combined = FeaturePipeline(rolling.Database("sqlite://")).build_features(
                pd.concat([matches, fixture], ignore_index=True)
            )
            result = combined.loc[combined["status"].eq("SCHEDULED")].reset_index(drop=True)
            result["feature_data_cutoff"] = matches["utc_date"].max()
            return result.head(max_matches)

    artifact = tmp_path / "bundle.joblib"
    bundle = train_outcome_model(
        artifact_path=artifact, evaluation_version="synthetic-v4", pipeline=TrainingPipeline()
    )
    assert bundle is not None
    loaded = load_model_bundle(artifact)

    assert set(RATING_FEATURES) <= set(loaded.feature_names) == set(MODEL_FEATURES)
    assert loaded.metadata["model_name"] == MODEL_NAME
    assert loaded.metadata["feature_parameters"]["promoted_rate_penalty"] == pytest.approx(0.3)
    assert "xgboost" not in loaded.metadata["runtime"]
    predictions = get_predictions(
        bundle=loaded, pipeline=ServingPipeline(), persist=False, max_matches=1
    )
    assert len(predictions) == 1
    total = sum(predictions[0][key] for key in ("pred_home_win", "pred_draw", "pred_away_win"))
    assert total == pytest.approx(1.0)
    assert predictions[0]["pred_home_goals"] > 0


def test_per_match_log_loss_scores_the_observed_outcome() -> None:
    probabilities = np.array([[0.2, 0.3, 0.5], [0.6, 0.3, 0.1]])
    losses = rolling.per_match_log_loss(np.array([2, 0]), probabilities)

    assert losses == pytest.approx([-np.log(0.5), -np.log(0.6)])
    assert np.isfinite(rolling.per_match_log_loss(np.array([0]), np.array([[0.0, 0.5, 0.5]]))).all()


def test_paired_bootstrap_is_seeded_and_brackets_the_mean() -> None:
    rng = np.random.default_rng(3)
    differences = rng.normal(0.02, 0.3, size=500)

    first = rolling.paired_bootstrap(differences)
    second = rolling.paired_bootstrap(differences)

    assert first == second
    assert first["ci95_low"] < first["mean_difference"] < first["ci95_high"]
    assert first["matches"] == 500 and first["resamples"] == rolling.BOOTSTRAP_RESAMPLES
    constant = rolling.paired_bootstrap(np.full(50, 0.01))
    assert constant["ci95_low"] == pytest.approx(0.01) == constant["ci95_high"]
    with pytest.raises(ValueError):
        rolling.paired_bootstrap(np.array([]))


@pytest.mark.filterwarnings("ignore:The least populated class in y:UserWarning")
def test_benchmark_reports_model_minus_bookmaker_intervals(tmp_path: Path) -> None:
    def loader(league, requested, *, cache_dir, allow_unpinned):
        files = [
            SeasonFile(
                league, season, f"synthetic://{season}", tmp_path / f"{season}.csv", "a" * 64, True
            )
            for season in requested
        ]
        return _synthetic_league(requested), files

    report = rolling.run_benchmark(
        rolling.BenchmarkConfig(league="E0", history_start=2019, test_seasons=(2021, 2022)),
        loader=loader,
    )

    for fold in report["folds"]:
        gap = fold["model_minus_bookmaker_log_loss"]
        assert "differences" not in gap
        assert (
            gap["matches"] == 90 and gap["ci95_low"] <= gap["mean_difference"] <= gap["ci95_high"]
        )
    pooled = report["summary"]["model_minus_bookmaker_log_loss"]
    assert pooled["matches"] == 180
    json.dumps(report)  # the report must stay serializable once arrays are removed
    assert "Model − bookmaker LL (95% CI)" in rolling.render_markdown(report)


def test_parse_exposes_preclosing_market_separately_from_closing_benchmark() -> None:
    frame = fduk.parse_season(NEW_FORMAT_CSV.encode(), league="E0", season=2024)

    assert frame["market_source"].unique().tolist() == ["bet365-preclosing"]
    assert frame.loc[0, "market_home"] == pytest.approx((1 / 3.0) / (1 / 3.0 + 1 / 3.5 + 1 / 2.3))
    assert frame.loc[0, "market_home"] != pytest.approx(frame.loc[0, "bookmaker_home"])
    assert np.allclose(frame[["market_home", "market_draw", "market_away"]].sum(axis=1), 1.0)


def test_market_features_follow_the_preregistered_definitions() -> None:
    from evaluation import market

    frame = pd.DataFrame(
        {
            "market_home": [0.5],
            "market_draw": [0.25],
            "market_away": [0.25],
            "rating_home_goals": [1.6],
            "rating_away_goals": [0.8],
        }
    )
    result = market.add_market_features(frame)

    assert result.loc[0, "market_home_away_logit"] == pytest.approx(np.log(2.0))
    assert result.loc[0, "market_draw_logit"] == pytest.approx(np.log(0.25 / 0.75))
    assert result.loc[0, "log_rating_home_goals"] == pytest.approx(np.log(1.6))
    assert market.STACK_FEATURES[:2] == market.MARKET_FEATURES
    assert market.market_stack().named_steps["model"].C == 1.0


def _market_rows(n: int, *, candidate_edge: float, split: str) -> list[dict[str, object]]:
    rng = np.random.default_rng(5)
    rows = []
    for index in range(n):
        label = int(rng.integers(0, 3))
        base = np.full(3, 0.3)
        base[label] = 0.4
        sharper = base.copy()
        sharper[label] += candidate_edge
        sharper /= sharper.sum()
        rows.append(
            {
                "league": "E0",
                "season": 2022,
                "split": split,
                "row_key": f"k{index}",
                "label": label,
                "C0": base.tolist(),
                "C1": base.tolist(),
                "C2": sharper.tolist(),
                "C3": base.tolist(),
                "closing": base.tolist(),
            }
        )
    return rows


def test_market_decision_rule_adopts_only_with_interval_below_zero() -> None:
    from evaluation import market

    better = _market_rows(300, candidate_edge=0.1, split="development") + _market_rows(
        50, candidate_edge=0.0, split="post-selection"
    )
    adopted = market.summarize(better)
    assert adopted["decision"]["outcome"] == "adopt" and adopted["decision"]["candidate"] == "C2"

    same = _market_rows(300, candidate_edge=0.0, split="development") + _market_rows(
        50, candidate_edge=0.0, split="post-selection"
    )
    rejected = market.summarize(same)
    assert rejected["decision"]["outcome"] == "no-measurable-gain"
    assert "Market experiment results" in market.render_markdown(
        {"trainer_version": "4.0.1", "generated_at_utc": "now", "summary": rejected}
    )


def test_checked_in_market_experiment_matches_its_preregistered_decision() -> None:
    report = json.loads((EVALUATION_DOCS / "v5-market-experiment.json").read_text())
    development = report["summary"]["development"]

    assert report["development_seasons"] == ["2022-23", "2023-24", "2024-25"]
    assert development["matches"] == 5330
    assert report["summary"]["decision"]["outcome"] == "no-measurable-gain"
    for name in ("C2", "C3"):
        assert development["versus_market_C1"][name]["ci95_high"] >= 0
    assert (EVALUATION_DOCS / "v5-market-preregistration.md").exists()
