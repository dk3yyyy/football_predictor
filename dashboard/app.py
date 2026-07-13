from __future__ import annotations

import logging
import os
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from sqlalchemy.exc import SQLAlchemyError

from config.settings import DATABASE_URL
from dashboard.helpers import (
    METRIC_EXPLANATIONS,
    PredictionScope,
    available_teams,
    build_holdout_report,
    evaluation_status,
    format_expected_goals,
    format_utc,
    is_synthetic_bundle,
    list_prediction_scopes,
    load_prediction_metrics,
    load_prediction_rows,
    overview_metric_cards,
    prepare_performance_series,
    resolve_dashboard_database_url,
    scope_banner,
)
from db.database import Database
from db.demo_data import default_demo_database_url

# Streamlit 1.59 converts display tables on a worker thread. Pandas 3's default
# Arrow string inference can segfault in that path, so keep dashboard strings as objects.
pd.options.future.infer_string = False

logger = logging.getLogger(__name__)
RESPONSIBLE_USE = (
    "Probabilities are uncertain estimates, not certainties or financial recommendations. "
    "Retrospective performance does not establish future accuracy or betting profitability."
)

st.set_page_config(
    page_title="Football Forecasting Lab",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="auto",
)

st.markdown(
    """
    <style>
    [data-testid="stMetric"] {
        border: 1px solid color-mix(in srgb, currentColor 18%, transparent);
        border-radius: .65rem;
        padding: .85rem;
    }
    [data-testid="stDataFrame"] { overflow-x: auto; }
    @media (max-width: 768px) {
        [data-testid="column"] { min-width: 100% !important; }
        .block-container { padding-left: 1rem; padding-right: 1rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_database(database_url: str) -> Database:
    return Database(database_url)


@st.cache_data(ttl=300)
def cached_scopes(database_url: str) -> list[PredictionScope]:
    return list_prediction_scopes(get_database(database_url).engine)


@st.cache_data(ttl=300)
def cached_rows(
    database_url: str,
    scope: PredictionScope,
    evaluated: bool | None,
    from_date: str | None = None,
    limit: int | None = 100,
) -> pd.DataFrame:
    return load_prediction_rows(
        get_database(database_url).engine,
        scope,
        evaluated=evaluated,
        from_date=from_date,
        limit=limit,
    )


@st.cache_data(ttl=300)
def cached_metrics(database_url: str, scope: PredictionScope) -> dict[str, Any]:
    return load_prediction_metrics(get_database(database_url).engine, scope)


def percent(value: object) -> str:
    try:
        if value is None or pd.isna(value):
            return "Not available"
        return f"{float(str(value)):.1%}"
    except (TypeError, ValueError):
        return "Not available"


def decimal(value: object, digits: int = 3) -> str:
    try:
        if value is None or pd.isna(value):
            return "Not available"
        return f"{float(str(value)):.{digits}f}"
    except (TypeError, ValueError):
        return "Not available"


def safe_data(operation, fallback):
    try:
        return operation()
    except (SQLAlchemyError, OSError, ValueError) as exc:
        logger.exception("Dashboard data operation failed", exc_info=exc)
        st.error(
            "The local dashboard data is unavailable. Apply the database migration with "
            "`make init-db`, then refresh this page."
        )
        return fallback


def render_scope_notice(scope: PredictionScope, metrics: dict[str, Any]) -> None:
    message = scope_banner(
        scope,
        int(metrics.get("sample_count") or 0),
        metrics.get("evaluation_start"),
        metrics.get("evaluation_end"),
    )
    if scope.run_kind == "demo":
        st.warning(message, icon="🧪")
    else:
        st.info(message)
    st.caption(
        f"Scope: {scope.run_kind} · Model: {scope.model_name} · Version: {scope.model_version}"
    )


def forecast_table(frame: pd.DataFrame) -> list[dict[str, str]]:
    if frame.empty:
        return []
    records: list[dict[str, str]] = []
    for row in frame.to_dict(orient="records"):
        home = row.get("home_team")
        away = row.get("away_team")
        records.append(
            {
                "Kickoff (UTC)": format_utc(row.get("match_date")),
                "Fixture": (
                    f"{home if pd.notna(home) else 'Unknown'} vs "
                    f"{away if pd.notna(away) else 'Unknown'}"
                ),
                "Prediction created (UTC)": format_utc(row.get("created_at")),
                "Feature cutoff (UTC)": format_utc(row.get("feature_data_cutoff")),
                "Top outcome": (
                    str(row.get("predicted_outcome"))
                    if pd.notna(row.get("predicted_outcome"))
                    else "Not available"
                ),
                "Top probability": percent(row.get("top_outcome_probability")),
                "Home": percent(row.get("pred_home_win")),
                "Draw": percent(row.get("pred_draw")),
                "Away": percent(row.get("pred_away_win")),
                "Model-estimated goals": format_expected_goals(
                    row.get("pred_home_goals"), row.get("pred_away_goals")
                ),
            }
        )
    return records


def results_table(frame: pd.DataFrame) -> list[dict[str, str]]:
    if frame.empty:
        return []
    outcome_labels = {"HOME_TEAM": "Home", "DRAW": "Draw", "AWAY_TEAM": "Away"}
    records: list[dict[str, str]] = []
    for row in frame.to_dict(orient="records"):
        home = row.get("home_team")
        away = row.get("away_team")
        records.append(
            {
                "Kickoff (UTC)": format_utc(row.get("match_date")),
                "Fixture": (
                    f"{home if pd.notna(home) else 'Unknown'} vs "
                    f"{away if pd.notna(away) else 'Unknown'}"
                ),
                "Prediction created (UTC)": format_utc(row.get("created_at")),
                "Feature cutoff (UTC)": format_utc(row.get("feature_data_cutoff")),
                "Forecast": (
                    str(row.get("predicted_outcome"))
                    if pd.notna(row.get("predicted_outcome"))
                    else "Not available"
                ),
                "Actual": outcome_labels.get(str(row.get("actual_winner")), "Not available"),
                "Evaluation": evaluation_status(row.get("correct")),
                "Home": percent(row.get("pred_home_win")),
                "Draw": percent(row.get("pred_draw")),
                "Away": percent(row.get("pred_away_win")),
            }
        )
    return records


def render_forecasts(records: list[dict[str, str]]) -> None:
    for record in records:
        with st.container(border=True):
            st.markdown(f"**{record['Fixture']}**")
            st.caption(f"{record['Kickoff (UTC)']} · Top outcome: {record['Top outcome']}")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Top probability", record["Top probability"])
            col2.metric("Home", record["Home"])
            col3.metric("Draw", record["Draw"])
            col4.metric("Away", record["Away"])
            st.caption(
                "Model-estimated goals (not an exact-score forecast): "
                f"{record['Model-estimated goals']}"
            )
            st.caption(
                f"Prediction created: {record['Prediction created (UTC)']} · "
                f"Feature data cutoff: {record['Feature cutoff (UTC)']}"
            )


def render_results(records: list[dict[str, str]]) -> None:
    for record in records:
        with st.container(border=True):
            st.markdown(f"**{record['Fixture']} · {record['Evaluation']}**")
            st.caption(
                f"{record['Kickoff (UTC)']} · Forecast: {record['Forecast']} · "
                f"Actual: {record['Actual']}"
            )
            st.write(f"Home {record['Home']} · Draw {record['Draw']} · Away {record['Away']}")
            st.caption(
                f"Prediction created: {record['Prediction created (UTC)']} · "
                f"Feature data cutoff: {record['Feature cutoff (UTC)']}"
            )


explicit_database_url = os.environ.get("DATABASE_URL")
database_url = resolve_dashboard_database_url(
    explicit_database_url,
    DATABASE_URL,
    default_demo_database_url(),
)
database = get_database(database_url)

st.sidebar.title("Football Forecasting Lab")
page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Upcoming forecasts", "Evaluation", "Live results", "Methodology"],
)
if st.sidebar.button("Refresh local data", width="stretch"):
    cached_scopes.clear()
    cached_rows.clear()
    cached_metrics.clear()
    st.sidebar.success("Cached reads cleared. No external data was fetched.")
    st.rerun()

scope: PredictionScope | None = None
metrics: dict[str, Any] = {}
if page == "Evaluation":
    st.info(
        "BACKTEST · Frozen chronological holdout. These matches were not used to fit or "
        "calibrate the model."
    )
    st.sidebar.caption("Evaluation context: model bundle, independent of prediction-row filters")
else:
    scopes = safe_data(lambda: cached_scopes(database_url), [])
    if scopes:
        labels = {item.label: item for item in scopes}
        selected_label = st.sidebar.selectbox("Data context", list(labels))
        selected_scope = labels[selected_label]
        scope = selected_scope
        metrics = safe_data(lambda: cached_metrics(database_url, selected_scope), {})
        render_scope_notice(scope, metrics)
    else:
        st.info(
            "No prediction records are available. For a credential-free interface preview, run "
            "`make demo-data` and restart the dashboard. For real evaluation, follow the historical "
            "data and training steps in the README."
        )

if Path(database.engine.url.database or "").name == "football_predictor_demo.db":
    st.sidebar.caption("Local source: isolated synthetic demo database")
else:
    st.sidebar.caption("Local source: configured SQLite database")
st.sidebar.caption("Cached database reads expire after 5 minutes.")

if page == "Overview":
    st.title("Football forecasting, evaluated honestly")
    st.write(
        "Explore match-outcome probabilities and retrospective model evaluation. "
        "This is an experimental sports-analytics project, not betting advice."
    )
    if scope is None:
        st.subheader("Start with the offline interface demo")
        st.code("make demo-data\nmake run-dashboard", language="bash")
    else:
        upcoming = safe_data(
            lambda: cached_rows(database_url, scope, False, date.today().isoformat(), 50),
            pd.DataFrame(),
        )
        cards = overview_metric_cards(scope, metrics, upcoming_count=len(upcoming))
        columns = st.columns(len(cards))
        for column, (label, value) in zip(columns, cards, strict=True):
            display_value = percent(value) if label == "Live accuracy" else value
            column.metric(label, display_value)
        if scope.run_kind == "demo":
            st.caption("Demo rows exercise the interface only; performance metrics are suppressed.")
        elif scope.run_kind == "backtest":
            st.caption(
                "Stored retrospective rows are shown for context only. Use Evaluation for the "
                "authoritative frozen-holdout metrics and baselines."
            )
        else:
            st.caption(
                "Live accuracy is descriptive monitoring, not the frozen holdout result. "
                "Use Evaluation for proper probabilistic scores and baselines."
            )
        st.subheader("Next forecasts")
        if upcoming.empty:
            st.info("No scheduled forecasts match this context and date.")
        else:
            render_forecasts(forecast_table(upcoming.head(8)))
            st.caption(f"Showing {min(len(upcoming), 8)} of {len(upcoming)} loaded forecasts.")
    st.warning(RESPONSIBLE_USE)

elif page == "Upcoming forecasts":
    st.title("Upcoming forecasts")
    st.write("Compare all three outcome probabilities before kickoff. Outcome styling is neutral.")
    if scope is not None:
        date_filter = st.date_input("Show fixtures from", date.today())
        frame = safe_data(
            lambda: cached_rows(database_url, scope, False, date_filter.isoformat(), 50),
            pd.DataFrame(),
        )
        if frame.empty:
            st.info(
                "No scheduled forecasts match this context. Demo users can rerun `make demo-data`; "
                "real-data users must load fixtures and generate predictions separately."
            )
        else:
            team_options = available_teams(frame)
            col1, col2 = st.columns(2)
            selected_team = col1.selectbox("Team", ["All teams", *team_options])
            minimum_probability = col2.slider(
                "Minimum top-outcome probability", 0.0, 1.0, 0.0, 0.05
            )
            filtered = frame[frame["top_outcome_probability"] >= minimum_probability]
            if selected_team != "All teams":
                filtered = filtered[
                    (filtered["home_team"] == selected_team)
                    | (filtered["away_team"] == selected_team)
                ]
            st.caption(f"{len(filtered)} of {len(frame)} loaded forecasts match the filters.")
            if filtered.empty:
                st.info("No forecasts match these filters. Reset the controls to see all rows.")
            else:
                render_forecasts(forecast_table(filtered))
            st.caption("The dashboard loads at most 50 upcoming forecasts per context.")
    st.warning(RESPONSIBLE_USE)

elif page == "Evaluation":
    st.title("Frozen chronological holdout")
    st.write(
        "The model bundle is the authoritative retrospective evaluation artifact. Stored live, "
        "backtest and demo rows are never combined into this report."
    )
    try:
        from models.train import load_model_bundle

        bundle = load_model_bundle()
    except (FileNotFoundError, OSError, ValueError) as exc:
        logger.info("Model bundle unavailable for dashboard evaluation: %s", exc)
        st.info(
            "No evaluated model bundle is available. The offline demo does not create performance "
            "evidence. To run a real retrospective evaluation, load historical data, train the "
            "model, then return here."
        )
        st.code(
            "make init-db\nuv run --locked python backfill.py\n"
            "uv run --locked python -m models.train\nuv run --locked python seed_accuracy.py",
            language="bash",
        )
    else:
        if is_synthetic_bundle(bundle.metadata):
            st.warning(
                "SYNTHETIC/DEMO MODEL BUNDLE · Holdout metrics are suppressed because this "
                "artifact was fitted from synthetic or demo-labelled data. It is interface and "
                "pipeline evidence only, not model-performance evidence.",
                icon="🧪",
            )
            st.warning(RESPONSIBLE_USE)
            st.stop()
        report = build_holdout_report(bundle.metadata)
        st.caption(
            f"Model {report['model_name']} · Version {report['model_version']} · "
            f"Test window {report['evaluation_window']}"
        )
        if report["coverage"] == "Coverage metadata unavailable":
            st.warning(
                "Coverage metadata unavailable. Treat these numbers as a local holdout result, not "
                "a broad claim about leagues, seasons or future matches."
            )
        else:
            st.write("Data coverage", report["coverage"])
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Holdout sample (n)", report["sample_count"] or "Not available")
        col2.metric("Selective accuracy", percent(report["accuracy"]))
        col3.metric("Log loss", decimal(report["log_loss"]))
        col4.metric("Multiclass Brier", decimal(report["multiclass_brier"]))
        st.caption(
            f"Selective accuracy evaluates {report['accuracy_sample_count'] or 0} of "
            f"{report['sample_count'] or 0} holdout rows ({percent(report['accuracy_coverage'])} "
            f"coverage); {report['abstention_count'] or 0} probability ties abstained. "
            f"{METRIC_EXPLANATIONS['Accuracy']} {METRIC_EXPLANATIONS['Log loss']} "
            f"{METRIC_EXPLANATIONS['Multiclass Brier']}"
        )

        st.subheader("Baselines")
        st.markdown(
            f"**Calibrated model:** accuracy {percent(report['accuracy'])}; log loss "
            f"{decimal(report['log_loss'])}; Brier {decimal(report['multiclass_brier'])}."
        )
        st.markdown(
            f"**Training-window majority class on the same non-tied rows:** accuracy "
            f"{percent(report['majority_accuracy'])} "
            f"(n={report['majority_accuracy_sample_count'] or 0})."
        )
        st.markdown(
            f"**Training-window class priors:** log loss {decimal(report['prior_log_loss'])}; "
            f"Brier {decimal(report['prior_multiclass_brier'])}."
        )
        st.caption(
            f"{METRIC_EXPLANATIONS['Majority baseline']} "
            f"{METRIC_EXPLANATIONS['Prior-probability baseline']}"
        )

        st.subheader("Calibration")
        st.markdown(
            f"**Before calibration:** log loss {decimal(report['uncalibrated_log_loss'])}; "
            f"Brier {decimal(report['uncalibrated_multiclass_brier'])}; maximum ECE "
            f"{decimal(report['uncalibrated_maximum_ece'])}."
        )
        st.markdown(
            f"**After calibration:** log loss {decimal(report['log_loss'])}; Brier "
            f"{decimal(report['multiclass_brier'])}; maximum ECE "
            f"{decimal(report['maximum_ece'])}."
        )
        st.caption(METRIC_EXPLANATIONS["Calibration"])
        st.write("Class support", report["class_support"] or "Not available")
        st.write("Classwise ECE", report["classwise_ece"] or "Not available")
        st.caption(
            f"Calibration method: {report['calibration_method'] or 'Not available'} · "
            f"Training cutoff: {format_utc(report['training_cutoff'])} · "
            f"Bundle built: {format_utc(report['created_at'])}"
        )
        for limitation in report["limitations"]:
            st.warning(str(limitation))
    st.warning(RESPONSIBLE_USE)

elif page == "Live results":
    st.title("Live results")
    st.write("Operational monitoring for completed pre-kickoff forecasts.")
    if scope is not None and scope.run_kind != "live":
        st.info("Select a Live monitoring context in the sidebar to view live results.")
        if scope.run_kind == "demo":
            st.caption("Synthetic completed rows are not shown here as performance evidence.")
    elif scope is not None:
        frame = safe_data(lambda: cached_rows(database_url, scope, True, None, 100), pd.DataFrame())
        if frame.empty:
            st.info("No completed live predictions are available for this model version.")
        else:
            performance = prepare_performance_series(frame)
            col1, col2 = st.columns(2)
            col1.metric("Evaluated live predictions (n)", len(performance))
            col2.metric("Live accuracy", percent(performance["correct_int"].mean()))
            st.caption(
                f"Evaluation window: {format_utc(performance['match_date'].min(), date_only=True)} "
                f"to {format_utc(performance['match_date'].max(), date_only=True)}. "
                "Rows are ordered oldest to newest before calculation."
            )
            st.subheader("20-match rolling accuracy")
            chart = performance.set_index("match_date")[["rolling_accuracy"]].rename(
                columns={"rolling_accuracy": "20-match rolling accuracy"}
            )
            st.line_chart(chart, y_label="Accuracy", x_label="Kickoff (UTC)")
            observed = min(20, len(performance))
            st.caption(
                f"Latest window: {observed}/20 matches. Early windows are unstable until 20 "
                "evaluated matches are available."
            )
            correct_tab, incorrect_tab, all_tab = st.tabs(["Correct", "Incorrect", "All evaluated"])
            with correct_tab:
                correct = frame[frame["correct"] == 1]
                if correct.empty:
                    st.info("No correct forecasts in the loaded window.")
                else:
                    render_results(results_table(correct))
            with incorrect_tab:
                incorrect = frame[frame["correct"] == 0]
                if incorrect.empty:
                    st.info("No incorrect forecasts in the loaded window.")
                else:
                    render_results(results_table(incorrect))
            with all_tab:
                render_results(results_table(frame))
            st.caption("Showing at most the 100 most recent evaluated rows for this live context.")
    st.warning(RESPONSIBLE_USE)

else:
    st.title("Methodology and limitations")
    st.markdown(
        """
        This project treats football forecasting as a temporal sports-analytics problem.

        1. Historical matches are ordered by kickoff time.
        2. Features use information available before each kickoff.
        3. Goal-model stacking uses expanding-window out-of-fold predictions.
        4. Outcome probabilities are calibrated on a separate chronological window.
        5. A final chronological holdout remains untouched until evaluation.

        **Data contexts**

        - **Live**: predictions generated before kickoff and later matched with results.
        - **Backtest**: retrospective prediction rows, isolated from live monitoring.
        - **Synthetic demo**: fictional teams and hand-authored probabilities for UI testing only.

        Historical xG, odds, injuries and lineups remain excluded until reliable as-of snapshots
        exist. Data providers can impose authentication, rate limits, coverage gaps and schema
        changes. A clean holdout does not remove distribution shift or guarantee future accuracy.
        """
    )
    st.warning(RESPONSIBLE_USE)
    st.caption(
        "Stack: Python, pandas, scikit-learn, XGBoost, SQLAlchemy, FastAPI and Streamlit. "
        "See README.md for setup, data provenance and test commands."
    )
