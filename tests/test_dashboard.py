from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest
from sqlalchemy import create_engine, pool, text
from streamlit.testing.v1 import AppTest

from dashboard.helpers import (
    METRIC_EXPLANATIONS,
    PredictionScope,
    available_teams,
    build_holdout_report,
    evaluation_status,
    format_expected_goals,
    format_utc,
    list_prediction_scopes,
    load_prediction_metrics,
    load_prediction_rows,
    overview_metric_cards,
    prepare_performance_series,
    resolve_dashboard_database_url,
    scope_banner,
)

# Absolute: Streamlit >= 1.68 resolves relative AppTest paths against the calling file.
DASHBOARD_APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def _engine(path: Path):
    engine = create_engine(f"sqlite:///{path}", future=True, poolclass=pool.NullPool)
    with engine.begin() as connection:
        connection.execute(
            text(
                """
                CREATE TABLE predictions_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    match_id INTEGER NOT NULL,
                    source TEXT NOT NULL,
                    home_team TEXT,
                    away_team TEXT,
                    match_date TEXT,
                    league_key TEXT,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    run_kind TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    artifact_id TEXT NOT NULL,
                    pred_home_win FLOAT,
                    pred_draw FLOAT,
                    pred_away_win FLOAT,
                    pred_home_goals FLOAT,
                    pred_away_goals FLOAT,
                    feature_data_cutoff TEXT,
                    actual_winner TEXT,
                    correct BOOLEAN,
                    created_at TEXT
                )
                """
            )
        )
    return engine


def _insert(engine, **overrides: object) -> None:
    row = {
        "match_id": 1,
        "source": "fixture",
        "home_team": "Northbridge",
        "away_team": "Riverside",
        "match_date": "2026-08-01T15:00:00+00:00",
        "league_key": "league",
        "model_name": "temporal-stacked-xgboost",
        "model_version": "3.0.0",
        "run_kind": "live",
        "run_id": "run-1",
        "artifact_id": "artifact-1",
        "pred_home_win": 0.5,
        "pred_draw": 0.3,
        "pred_away_win": 0.2,
        "pred_home_goals": 1.4,
        "pred_away_goals": 0.9,
        "feature_data_cutoff": "2026-06-30T00:00:00+00:00",
        "actual_winner": None,
        "correct": None,
        "created_at": "2026-07-01T00:00:00+00:00",
    }
    row.update(overrides)
    with engine.begin() as connection:
        connection.execute(
            text(
                """
                INSERT INTO predictions_log (
                    match_id, source, home_team, away_team, match_date, league_key,
                    model_name, model_version, run_kind, run_id, artifact_id,
                    pred_home_win, pred_draw, pred_away_win,
                    pred_home_goals, pred_away_goals, feature_data_cutoff,
                    actual_winner, correct, created_at
                ) VALUES (
                    :match_id, :source, :home_team, :away_team, :match_date, :league_key,
                    :model_name, :model_version, :run_kind, :run_id, :artifact_id,
                    :pred_home_win, :pred_draw, :pred_away_win,
                    :pred_home_goals, :pred_away_goals, :feature_data_cutoff,
                    :actual_winner, :correct, :created_at
                )
                """
            ),
            row,
        )


def test_prediction_query_isolates_scope_and_selects_latest_duplicate(tmp_path: Path) -> None:
    engine = _engine(tmp_path / "mixed.db")
    _insert(engine, pred_home_win=0.41, created_at="2026-07-01T00:00:00+00:00")
    _insert(engine, pred_home_win=0.61, run_id="rerun", created_at="2026-07-02T00:00:00+00:00")
    _insert(engine, model_version="4.0.0", pred_home_win=0.71)
    _insert(engine, run_kind="backtest", pred_home_win=0.21)
    _insert(engine, run_kind="demo", model_name="synthetic-demo-model", model_version="fixture-v1")

    rows = load_prediction_rows(
        engine,
        PredictionScope("live", "temporal-stacked-xgboost", "3.0.0"),
        evaluated=False,
    )

    assert len(rows) == 1
    assert rows.iloc[0]["pred_home_win"] == pytest.approx(0.61)
    assert rows.iloc[0]["run_id"] == "rerun"
    assert set(rows["run_kind"]) == {"live"}
    assert set(rows["model_version"]) == {"3.0.0"}


def test_prediction_rows_expose_creation_and_feature_cutoff_timestamps(tmp_path: Path) -> None:
    engine = _engine(tmp_path / "chronology.db")
    _insert(engine)

    rows = load_prediction_rows(
        engine,
        PredictionScope("live", "temporal-stacked-xgboost", "3.0.0"),
        evaluated=False,
    )

    assert rows.iloc[0]["created_at"] == "2026-07-01T00:00:00+00:00"
    assert rows.iloc[0]["feature_data_cutoff"] == "2026-06-30T00:00:00+00:00"


def test_prediction_query_filters_after_selecting_latest_duplicate(tmp_path: Path) -> None:
    engine = _engine(tmp_path / "duplicate-status.db")
    _insert(
        engine,
        actual_winner="HOME_TEAM",
        correct=True,
        created_at="2026-07-01T00:00:00+00:00",
    )
    _insert(
        engine,
        run_id="latest-rerun",
        actual_winner=None,
        correct=None,
        created_at="2026-07-02T00:00:00+00:00",
    )

    evaluated = load_prediction_rows(
        engine,
        PredictionScope("live", "temporal-stacked-xgboost", "3.0.0"),
        evaluated=True,
    )

    assert evaluated.empty


def test_prediction_query_uses_row_id_to_select_duplicate_when_timestamps_match(
    tmp_path: Path,
) -> None:
    engine = _engine(tmp_path / "duplicate-tie.db")
    _insert(engine, pred_home_win=0.41)
    _insert(engine, run_id="later-id", pred_home_win=0.61)

    rows = load_prediction_rows(
        engine,
        PredictionScope("live", "temporal-stacked-xgboost", "3.0.0"),
        evaluated=False,
    )

    assert len(rows) == 1
    assert rows.iloc[0]["run_id"] == "later-id"
    assert rows.iloc[0]["pred_home_win"] == pytest.approx(0.61)


def test_prediction_query_keeps_same_numeric_match_from_distinct_providers(tmp_path: Path) -> None:
    engine = _engine(tmp_path / "provider-scope.db")
    _insert(engine, source="provider-a", home_team="A")
    _insert(engine, source="provider-b", home_team="B")

    rows = load_prediction_rows(
        engine,
        PredictionScope("live", "temporal-stacked-xgboost", "3.0.0", "artifact-1"),
        evaluated=False,
    )

    assert set(rows["source"]) == {"provider-a", "provider-b"}


def test_metrics_share_scope_contract_and_exclude_demo_and_backtest(tmp_path: Path) -> None:
    engine = _engine(tmp_path / "metrics.db")
    _insert(engine, actual_winner="HOME_TEAM", correct=True)
    _insert(engine, match_id=4, actual_winner="HOME_TEAM", correct=None)
    _insert(engine, match_id=2, run_kind="backtest", actual_winner="AWAY_TEAM", correct=False)
    _insert(
        engine,
        match_id=3,
        run_kind="demo",
        model_name="synthetic-demo-model",
        model_version="fixture-v1",
        actual_winner="DRAW",
        correct=False,
    )

    metrics = load_prediction_metrics(
        engine, PredictionScope("live", "temporal-stacked-xgboost", "3.0.0")
    )

    assert metrics["sample_count"] == 1
    assert metrics["correct_count"] == 1
    assert metrics["accuracy"] == 1.0
    assert metrics["evaluation_start"] == "2026-08-01T15:00:00+00:00"
    assert metrics["evaluation_end"] == "2026-08-01T15:00:00+00:00"

    evaluated = load_prediction_rows(
        engine,
        PredictionScope("live", "temporal-stacked-xgboost", "3.0.0"),
        evaluated=True,
        limit=None,
    )
    assert evaluated["match_id"].tolist() == [1]


def test_dashboard_excludes_historical_post_kickoff_live_rows(tmp_path: Path) -> None:
    engine = _engine(tmp_path / "post-kickoff.db")
    _insert(
        engine,
        actual_winner="HOME_TEAM",
        correct=True,
        created_at="2026-08-01T15:00:00+00:00",
    )

    scope = PredictionScope("live", "temporal-stacked-xgboost", "3.0.0")

    assert load_prediction_rows(engine, scope, evaluated=True, limit=None).empty
    assert load_prediction_metrics(engine, scope)["sample_count"] == 0
    assert scope not in list_prediction_scopes(engine)


def test_empty_scope_metrics_are_explicitly_unavailable(tmp_path: Path) -> None:
    engine = _engine(tmp_path / "empty-metrics.db")

    metrics = load_prediction_metrics(
        engine, PredictionScope("live", "temporal-stacked-xgboost", "3.0.0")
    )

    assert metrics == {
        "sample_count": 0,
        "correct_count": 0,
        "accuracy": None,
        "evaluation_start": None,
        "evaluation_end": None,
        "latest_prediction_at": None,
    }


def test_performance_series_is_chronological_before_rolling_calculation() -> None:
    rows = pd.DataFrame(
        {
            "match_date": [
                "2026-01-03T15:00:00+00:00",
                "2026-01-01T15:00:00+00:00",
                "2026-01-02T15:00:00+00:00",
            ],
            "correct": [True, True, False],
        }
    )

    result = prepare_performance_series(rows, rolling_window=2)

    assert result["match_date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2026-01-01",
        "2026-01-02",
        "2026-01-03",
    ]
    assert result["cumulative_accuracy"].tolist() == pytest.approx([1.0, 0.5, 2 / 3])
    assert result["rolling_accuracy"].tolist() == pytest.approx([1.0, 0.5, 0.5])


def test_performance_series_uses_row_id_to_break_equal_kickoff_times() -> None:
    rows = pd.DataFrame(
        {
            "id": [2, 1, 3],
            "match_date": [
                "2026-01-01T15:00:00+00:00",
                "2026-01-01T15:00:00+00:00",
                "2026-01-02T15:00:00+00:00",
            ],
            "correct": [False, True, True],
        }
    )

    result = prepare_performance_series(rows, rolling_window=2)

    assert result["id"].tolist() == [1, 2, 3]
    assert result["rolling_accuracy"].tolist() == pytest.approx([1.0, 0.5, 0.5])


def test_performance_series_drops_malformed_dates_without_inventing_results() -> None:
    rows = pd.DataFrame({"match_date": [None, "not-a-date"], "correct": [True, False]})

    result = prepare_performance_series(rows)

    assert result.empty
    assert list(result.columns) == [
        "match_date",
        "correct",
        "correct_int",
        "cumulative_accuracy",
        "rolling_accuracy",
    ]


def test_optional_expected_goals_have_human_readable_fallback() -> None:
    assert format_expected_goals(None, None) == "Not available"
    assert format_expected_goals("invalid", 0.876) == "Not available"
    assert format_expected_goals(1.234, 0.876) == "1.2–0.9"


def test_malformed_timestamp_has_human_readable_fallback() -> None:
    assert format_utc("not-a-date") == "Not available"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (True, "Correct"),
        (False, "Incorrect"),
        (1, "Correct"),
        (0, "Incorrect"),
        (None, "Not evaluated"),
        (float("nan"), "Not evaluated"),
    ],
)
def test_evaluation_status_does_not_treat_missing_values_as_correct(
    value: object, expected: str
) -> None:
    assert evaluation_status(value) == expected


def test_backtest_overview_cards_never_present_row_accuracy() -> None:
    scope = PredictionScope("backtest", "temporal-stacked-xgboost", "3.0.0")

    cards = overview_metric_cards(
        scope,
        {"sample_count": 12, "accuracy": 0.99},
        upcoming_count=4,
    )

    labels = [label for label, _value in cards]
    assert labels == ["Evaluated stored rows (n)", "Unevaluated stored rows (n)"]
    assert "Accuracy" not in labels


def test_available_teams_uses_plain_values_without_dataframe_reindexing() -> None:
    frame = pd.DataFrame({"home_team": ["Zulu", "Alpha"], "away_team": ["Alpha", None]})

    assert available_teams(frame) == ["Alpha", "Zulu"]


def test_demo_banner_forbids_performance_interpretation() -> None:
    banner = scope_banner(PredictionScope("demo", "synthetic-demo-model", "fixture-v1"), 4)

    assert banner == (
        "SYNTHETIC DEMO · Fictional teams and hand-authored probabilities for interface "
        "testing. Do not interpret these numbers as model performance."
    )


def test_dashboard_uses_demo_database_only_when_default_has_no_predictions(tmp_path: Path) -> None:
    primary = _engine(tmp_path / "primary.db")
    demo = _engine(tmp_path / "demo.db")
    _insert(
        demo,
        run_kind="demo",
        model_name="synthetic-demo-model",
        model_version="fixture-v1",
    )

    assert resolve_dashboard_database_url(None, str(primary.url), str(demo.url)) == str(demo.url)

    _insert(primary)
    assert resolve_dashboard_database_url(None, str(primary.url), str(demo.url)) == str(primary.url)
    assert (
        resolve_dashboard_database_url("sqlite:///explicit.db", str(primary.url), str(demo.url))
        == "sqlite:///explicit.db"
    )


def test_holdout_report_maps_metrics_baselines_and_calibration() -> None:
    metadata = {
        "schema_version": "2",
        "model_name": "temporal-stacked-xgboost",
        "model_version": "3.0.0",
        "created_at": "2026-07-01T00:00:00+00:00",
        "training_cutoff": "2025-01-01T00:00:00+00:00",
        "label_order": ["AWAY", "DRAW", "HOME"],
        "split_boundaries": {
            "test_start": "2025-02-01T00:00:00+00:00",
            "test_end": "2025-03-01T00:00:00+00:00",
        },
        "holdout_row_key_hash": "abc123",
        "calibration_method": "sigmoid",
        "metrics": {
            "sample_count": 30,
            "accuracy_sample_count": 27,
            "abstention_count": 3,
            "accuracy_coverage": 0.9,
            "class_support": [8, 7, 15],
            "accuracy": 0.6,
            "log_loss": 0.91,
            "multiclass_brier": 0.52,
            "majority_accuracy": 0.5,
            "majority_accuracy_sample_count": 27,
            "prior_log_loss": 1.02,
            "prior_multiclass_brier": 0.61,
            "calibration": {
                "classwise_ece": {"AWAY": 0.08, "DRAW": 0.12, "HOME": 0.05},
                "maximum_ece": 0.12,
            },
            "uncalibrated": {
                "log_loss": 0.98,
                "multiclass_brier": 0.58,
                "calibration": {"maximum_ece": 0.16},
            },
        },
    }

    report = build_holdout_report(metadata)

    assert report["sample_count"] == 30
    assert report["accuracy_sample_count"] == 27
    assert report["abstention_count"] == 3
    assert report["accuracy_coverage"] == pytest.approx(0.9)
    assert report["majority_accuracy_sample_count"] == 27
    assert report["evaluation_window"] == "2025-02-01 to 2025-03-01"
    assert report["class_support"] == {"Away": 8, "Draw": 7, "Home": 15}
    assert report["accuracy"] == pytest.approx(0.6)
    assert report["log_loss"] == pytest.approx(0.91)
    assert report["multiclass_brier"] == pytest.approx(0.52)
    assert report["majority_accuracy"] == pytest.approx(0.5)
    assert report["prior_log_loss"] == pytest.approx(1.02)
    assert report["prior_multiclass_brier"] == pytest.approx(0.61)
    assert report["maximum_ece"] == pytest.approx(0.12)
    assert report["uncalibrated_log_loss"] == pytest.approx(0.98)
    assert report["uncalibrated_multiclass_brier"] == pytest.approx(0.58)
    assert report["uncalibrated_maximum_ece"] == pytest.approx(0.16)
    assert report["coverage"] == "Coverage metadata unavailable"


def test_holdout_report_does_not_fabricate_unavailable_metrics() -> None:
    report = build_holdout_report({})

    assert report["sample_count"] is None
    assert report["accuracy"] is None
    assert report["log_loss"] is None
    assert report["multiclass_brier"] is None
    assert report["majority_accuracy"] is None
    assert report["class_support"] == {}
    assert report["evaluation_window"] == "Not available to Not available"


def test_majority_baseline_is_described_as_data_dependent_not_random() -> None:
    explanation = METRIC_EXPLANATIONS["Majority baseline"]

    assert explanation == "Always predicts the most common outcome in the training window."
    assert "random" not in explanation.lower()


def test_evaluation_ignores_demo_selector_and_uses_backtest_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = _engine(tmp_path / "demo-evaluation.db")
    _insert(
        engine,
        run_kind="demo",
        model_name="synthetic-demo-model",
        model_version="fixture-v1",
    )
    monkeypatch.setenv("DATABASE_URL", str(engine.url))
    metadata = {
        "model_name": "temporal-stacked-xgboost",
        "model_version": "3.0.0",
        "label_order": ["AWAY", "DRAW", "HOME"],
        "split_boundaries": {"test_start": "2025-02-01", "test_end": "2025-03-01"},
        "metrics": {
            "sample_count": 3,
            "class_support": [1, 1, 1],
            "accuracy": 1 / 3,
            "log_loss": 1.1,
            "multiclass_brier": 0.67,
            "majority_accuracy": 1 / 3,
            "prior_log_loss": 1.1,
            "prior_multiclass_brier": 0.67,
        },
    }
    app = AppTest.from_file(str(DASHBOARD_APP), default_timeout=20).run()

    with patch(
        "models.train.load_model_bundle",
        return_value=SimpleNamespace(metadata=metadata),
    ):
        app.sidebar.radio[0].set_value("Evaluation").run()

    assert not app.exception
    assert len(app.sidebar.selectbox) == 0
    assert any("BACKTEST · Frozen chronological holdout" in item.value for item in app.info)
    assert not any("SYNTHETIC DEMO" in item.value for item in app.warning)
    assert any(metric.label == "Holdout sample (n)" for metric in app.metric)


def test_evaluation_suppresses_synthetic_bundle_metrics_with_unmistakable_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = _engine(tmp_path / "synthetic-bundle.db")
    monkeypatch.setenv("DATABASE_URL", str(engine.url))
    metadata = {
        "model_name": "temporal-stacked-xgboost",
        "model_version": "synthetic-evaluation",
        "data_provenance": "synthetic_fixture",
        "data_coverage": {
            "sources": ["synthetic"],
            "competitions": ["synthetic"],
            "seasons": ["2026"],
        },
        "metrics": {"sample_count": 50, "accuracy": 0.98, "log_loss": 0.1},
    }
    app = AppTest.from_file(str(DASHBOARD_APP), default_timeout=20).run()

    with patch(
        "models.train.load_model_bundle",
        return_value=SimpleNamespace(metadata=metadata),
    ):
        app.sidebar.radio[0].set_value("Evaluation").run()

    assert not app.exception
    assert any("SYNTHETIC/DEMO MODEL BUNDLE" in item.value for item in app.warning)
    assert not any(metric.label == "Holdout sample (n)" for metric in app.metric)


def test_dashboard_uses_match_intelligence_design_system() -> None:
    source = Path("dashboard/app.py").read_text(encoding="utf-8")

    # Product-level structure, not a recoloured default Streamlit page.
    assert "render_page_header(" in source
    assert "render_sidebar_brand(" in source
    assert "match-intel-hero" in source
    assert "fixture-shell" in source
    assert "fixture-versus" in source
    assert "probability-grid" in source
    assert "overview-kpi-grid" in source
    assert "context-chip" in source
    assert "status-dot" in source

    # A complete light-purple system with technical mono labels and visible focus.
    assert "--canvas: #f7f7fc" in source
    assert "--rail: #180d35" in source
    assert "--accent: #7132f5" in source
    assert "--cyan: #18b6c9" in source
    assert "--mono:" in source
    assert ".probability-cell:first-child .probability-label { color: #fff; }" in source
    assert ":focus-visible" in source

    # Responsive behavior is explicit at phone and tablet widths.
    assert "@media (max-width: 1024px)" in source
    assert "padding-top: 4.75rem" in source
    assert "min-height: 2.75rem" in source
    assert "@media (max-width: 640px)" in source
    assert ".probability-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }" in source
    assert ".match-intel-hero { grid-template-columns: 1fr; }" in source


def test_evaluation_missing_bundle_still_uses_backtest_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = _engine(tmp_path / "demo-missing-bundle.db")
    _insert(
        engine,
        run_kind="demo",
        model_name="synthetic-demo-model",
        model_version="fixture-v1",
    )
    monkeypatch.setenv("DATABASE_URL", str(engine.url))
    app = AppTest.from_file(str(DASHBOARD_APP), default_timeout=20).run()

    with patch("models.train.load_model_bundle", side_effect=FileNotFoundError):
        app.sidebar.radio[0].set_value("Evaluation").run()

    assert not app.exception
    assert len(app.sidebar.selectbox) == 0
    assert any("BACKTEST · Frozen chronological holdout" in item.value for item in app.info)
    assert any("No evaluated model bundle is available" in item.value for item in app.info)
    assert not any("SYNTHETIC DEMO" in item.value for item in app.warning)
