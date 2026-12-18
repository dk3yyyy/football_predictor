from __future__ import annotations

import html
import logging
import os
from collections.abc import Sequence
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
    :root {
        --canvas: #f7f7fc;
        --rail: #180d35;
        --rail-soft: #28164f;
        --surface: #ffffff;
        --surface-soft: #f1effb;
        --accent: #7132f5;
        --accent-deep: #5320c7;
        --accent-pale: #ece6ff;
        --cyan: #18b6c9;
        --ink: #171321;
        --muted: #696579;
        --line: #e4e1ed;
        --success: #12805c;
        --warning: #a35f00;
        --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        --sans: Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    html, body, [class*="css"] { font-family: var(--sans); }
    .stApp {
        background:
            radial-gradient(circle at 94% 0%, rgba(113, 50, 245, .12), transparent 27rem),
            linear-gradient(180deg, #fbfaff 0%, var(--canvas) 52%, #f9f8fd 100%);
        color: var(--ink);
    }
    [data-testid="stHeader"] {
        background: rgba(247, 247, 252, .78);
        backdrop-filter: blur(18px);
        border-bottom: 1px solid rgba(228, 225, 237, .75);
    }
    .block-container { max-width: 1180px; padding-top: 2rem; padding-bottom: 5rem; }
    .main h1, .main h2, .main h3 { color: var(--ink); letter-spacing: -.035em; }
    .main h2 { margin-top: 2.4rem; }
    .main p { color: var(--muted); }
    .main a { color: var(--accent-deep); }

    /* Command rail */
    [data-testid="stSidebar"] {
        background:
            radial-gradient(circle at 20% 0%, rgba(113, 50, 245, .72), transparent 16rem),
            linear-gradient(180deg, var(--rail-soft), var(--rail) 72%);
        border-right: 1px solid rgba(255,255,255,.1);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.4rem; }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #f7f3ff; }
    .rail-brand { padding: .35rem .15rem 1.15rem; border-bottom: 1px solid rgba(255,255,255,.12); margin-bottom: 1rem; }
    .rail-mark { width: 2.35rem; height: 2.35rem; display: grid; place-items: center; border-radius: .75rem; background: linear-gradient(135deg, #9f7aea, var(--accent)); box-shadow: 0 .8rem 2rem rgba(0,0,0,.25); color: white; font-weight: 800; margin-bottom: .85rem; }
    .rail-brand h1 { margin: 0; font-size: 1.08rem; line-height: 1.15; letter-spacing: -.025em; }
    .rail-brand p { margin: .4rem 0 0; color: #bdb2d5 !important; font: 600 .69rem/1.4 var(--mono); text-transform: uppercase; letter-spacing: .09em; }
    [data-testid="stSidebar"] [role="radiogroup"] { gap: .28rem; }
    [data-testid="stSidebar"] [role="radiogroup"] label {
        min-height: 2.75rem; padding: .62rem .72rem; border-radius: .65rem;
        transition: background-color .16s ease, transform .16s ease;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:hover { background: rgba(255,255,255,.08); transform: translateX(2px); }
    [data-testid="stSidebar"] button[kind="secondary"] {
        min-height: 2.75rem; background: rgba(255,255,255,.1); border: 1px solid rgba(255,255,255,.18); border-radius: .7rem;
    }
    [data-testid="stSidebar"] button[kind="secondary"] p { color: #fff; font-weight: 700; }
    [data-testid="stSidebar"] button[kind="secondary"]:hover { background: rgba(255,255,255,.17); border-color: rgba(255,255,255,.28); }

    /* Product hero */
    .match-intel-hero {
        position: relative; overflow: hidden; display: grid; grid-template-columns: minmax(0, 1fr) auto;
        gap: 1.5rem; align-items: end; padding: 2rem 2.1rem; margin: .4rem 0 1.5rem;
        background: linear-gradient(135deg, #211044 0%, #34156e 55%, #5a24c9 100%);
        border: 1px solid rgba(255,255,255,.12); border-radius: 1.25rem;
        box-shadow: 0 1.35rem 3.5rem rgba(43, 21, 91, .2);
    }
    .match-intel-hero::after { content: ""; position: absolute; width: 18rem; height: 18rem; right: -5rem; top: -9rem; border: 1px solid rgba(255,255,255,.16); border-radius: 50%; box-shadow: 0 0 0 3rem rgba(255,255,255,.035), 0 0 0 6rem rgba(255,255,255,.025); }
    .hero-copy, .hero-status { position: relative; z-index: 1; }
    .hero-eyebrow { color: #cdbfff; font: 700 .7rem/1.3 var(--mono); letter-spacing: .13em; text-transform: uppercase; }
    .match-intel-hero h1 { color: #fff; font-size: clamp(2rem, 4vw, 3.45rem); line-height: .98; letter-spacing: -.055em; max-width: 14ch; margin: .72rem 0 .85rem; }
    .match-intel-hero p { color: #d9d1e9; font-size: .98rem; line-height: 1.55; max-width: 62ch; margin: 0; }
    .hero-status { display: flex; flex-wrap: wrap; justify-content: flex-end; gap: .5rem; max-width: 18rem; }
    .context-chip { display: inline-flex; align-items: center; gap: .45rem; color: #f8f6ff; background: rgba(255,255,255,.1); border: 1px solid rgba(255,255,255,.16); border-radius: 999px; padding: .48rem .7rem; font: 650 .7rem/1 var(--mono); white-space: nowrap; }
    .status-dot { width: .46rem; height: .46rem; border-radius: 50%; background: #47e1b5; box-shadow: 0 0 0 .2rem rgba(71,225,181,.14); }

    /* Compact overview signals */
    .overview-kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(12rem, 1fr)); gap: .85rem; margin: 0 0 .85rem; }
    .overview-kpi { min-width: 0; padding: 1rem 1.05rem; background: rgba(255,255,255,.92); border: 1px solid var(--line); border-radius: 1rem; box-shadow: 0 .6rem 1.6rem rgba(34,22,68,.055); }
    .overview-kpi::before { content: ""; display: block; width: 2.1rem; height: .22rem; margin-bottom: .72rem; border-radius: 999px; background: linear-gradient(90deg, var(--accent), var(--cyan)); }
    .overview-kpi-label { color: var(--muted); font: 650 .67rem/1.3 var(--mono); text-transform: uppercase; letter-spacing: .07em; }
    .overview-kpi-value { overflow-wrap: anywhere; color: var(--ink); font-size: clamp(1.5rem, 2.6vw, 2rem); font-weight: 780; line-height: 1.08; letter-spacing: -.045em; margin-top: .28rem; }

    /* Native Streamlit surfaces */
    [data-testid="stAlert"] { border-radius: .8rem; border-width: 1px; box-shadow: none; }
    [data-testid="stMetric"] {
        min-height: 7.6rem; padding: 1.15rem 1.1rem; background: rgba(255,255,255,.9);
        border: 1px solid var(--line); border-radius: 1rem; box-shadow: 0 .6rem 1.6rem rgba(34,22,68,.055);
    }
    [data-testid="stMetric"]::before { content: ""; display: block; width: 2.1rem; height: .22rem; margin-bottom: .85rem; border-radius: 999px; background: linear-gradient(90deg, var(--accent), var(--cyan)); }
    [data-testid="stMetricLabel"] { color: var(--muted); font: 650 .69rem/1.3 var(--mono); text-transform: uppercase; letter-spacing: .07em; }
    [data-testid="stMetricValue"] { color: var(--ink); font-weight: 750; letter-spacing: -.04em; }
    [data-testid="stVerticalBlockBorderWrapper"] { background: transparent; border: 0; box-shadow: none; }
    .main button[kind="secondary"] { min-height: 2.75rem; background: var(--accent); color: #fff; border: 0; border-radius: .72rem; font-weight: 700; }
    .main button[kind="secondary"]:hover { background: var(--accent-deep); color: #fff; }
    div[data-baseweb="select"] > div, [data-testid="stDateInput"] input { border-radius: .7rem; border-color: var(--line); }
    div[data-baseweb="slider"] [role="slider"] { background: var(--accent); border-color: #fff; box-shadow: 0 0 0 3px rgba(113,50,245,.16); }
    [data-testid="stDataFrame"] { overflow-x: auto; border: 1px solid var(--line); border-radius: .9rem; }

    /* Match intelligence cards */
    .fixture-shell { overflow: hidden; margin: .9rem 0; background: rgba(255,255,255,.94); border: 1px solid var(--line); border-radius: 1.05rem; box-shadow: 0 .65rem 1.8rem rgba(34,22,68,.065); }
    .fixture-head { display: grid; grid-template-columns: minmax(0,1fr) auto; gap: 1rem; align-items: center; padding: 1.05rem 1.15rem .9rem; border-bottom: 1px solid var(--line); }
    .fixture-kicker { color: var(--accent-deep); font: 700 .67rem/1.4 var(--mono); text-transform: uppercase; letter-spacing: .1em; }
    .fixture-versus { color: var(--ink); font-size: 1.08rem; line-height: 1.25; font-weight: 760; letter-spacing: -.025em; margin-top: .2rem; }
    .fixture-top-pick { text-align: right; }
    .fixture-top-pick span { display: block; color: var(--muted); font: 650 .62rem/1.3 var(--mono); text-transform: uppercase; letter-spacing: .08em; }
    .fixture-top-pick strong { display: block; color: var(--accent-deep); font-size: 1.18rem; margin-top: .18rem; }
    .probability-grid { display: grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: .65rem; padding: 1rem 1.15rem; }
    .probability-cell { min-width: 0; padding: .8rem .82rem; background: var(--surface-soft); border: 1px solid transparent; border-radius: .78rem; }
    .probability-cell:first-child { background: var(--accent); }
    .probability-label { display: block; color: var(--muted); font: 650 .62rem/1.3 var(--mono); text-transform: uppercase; letter-spacing: .075em; }
    .probability-value { display: block; color: var(--ink); font-size: 1.22rem; font-weight: 780; letter-spacing: -.035em; margin-top: .25rem; }
    .probability-cell:first-child .probability-label { color: #fff; }
    .probability-cell:first-child .probability-value { color: #fff; }
    .fixture-meta { display: flex; flex-wrap: wrap; gap: .42rem 1.2rem; padding: 0 1.15rem 1rem; color: var(--muted); font: 500 .67rem/1.45 var(--mono); }
    .fixture-meta strong { color: #454052; font-weight: 700; }

    :focus-visible { outline: 3px solid #f4b942 !important; outline-offset: 3px !important; }
    @media (prefers-reduced-motion: reduce) { * { scroll-behavior: auto !important; transition-duration: .01ms !important; } }
    @media (max-width: 1024px) {
        .block-container { padding-top: 4.75rem; padding-left: 1.25rem; padding-right: 1.25rem; }
        .match-intel-hero { grid-template-columns: 1fr; }
        .hero-status { justify-content: flex-start; max-width: none; }
        [data-testid="stMetric"] { min-height: 7rem; }
    }
    @media (max-width: 640px) {
        .block-container { padding: 4.75rem .9rem 3.5rem; }
        .match-intel-hero { padding: 1.45rem 1.2rem; border-radius: 1rem; }
        .match-intel-hero h1 { font-size: 2.15rem; max-width: 11ch; }
        .hero-status { display: grid; grid-template-columns: 1fr; width: 100%; }
        .context-chip { white-space: normal; }
        .overview-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .65rem; }
        .overview-kpi { padding: .85rem .8rem; }
        .overview-kpi-value { font-size: 1.42rem; }
        [data-testid="column"] { min-width: 100% !important; }
        [data-testid="stMetric"] { min-height: 6.7rem; }
        .fixture-head { grid-template-columns: 1fr; }
        .fixture-top-pick { text-align: left; display: flex; align-items: baseline; gap: .55rem; }
        .probability-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        .fixture-meta { display: grid; grid-template-columns: 1fr; gap: .42rem; }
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


def render_sidebar_brand() -> None:
    st.sidebar.markdown(
        """
        <div class="rail-brand">
          <div class="rail-mark" aria-hidden="true">F</div>
          <h1>Football Forecasting Lab</h1>
          <p>Match intelligence · v1</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(
    eyebrow: str,
    title: str,
    description: str,
    scope: PredictionScope | None = None,
    *,
    context: str | None = None,
    model_label: str | None = None,
) -> None:
    run_kind = scope.run_kind.replace("_", " ").title() if scope else "Local workspace"
    model = model_label or (scope.model_version if scope else "No model selected")
    context_label = context or run_kind
    st.markdown(
        f"""
        <section class="match-intel-hero" aria-labelledby="page-title">
          <div class="hero-copy">
            <div class="hero-eyebrow">{html.escape(eyebrow)}</div>
            <h1 id="page-title">{html.escape(title)}</h1>
            <p>{html.escape(description)}</p>
          </div>
          <div class="hero-status" aria-label="Dashboard context">
            <span class="context-chip"><span class="status-dot" aria-hidden="true"></span>{html.escape(context_label)}</span>
            <span class="context-chip">Model · {html.escape(model)}</span>
            <span class="context-chip">Pre-kickoff only</span>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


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


def render_overview_kpis(cards: Sequence[tuple[str, object]]) -> None:
    items = []
    for label, value in cards:
        display_value = percent(value) if label == "Live accuracy" else str(value)
        items.append(
            '<div class="overview-kpi">'
            f'<div class="overview-kpi-label">{html.escape(label)}</div>'
            f'<div class="overview-kpi-value">{html.escape(display_value)}</div>'
            "</div>"
        )
    st.markdown(
        f'<section class="overview-kpi-grid" aria-label="Forecast overview">{"".join(items)}</section>',
        unsafe_allow_html=True,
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
        values = {key: html.escape(str(value)) for key, value in record.items()}
        st.markdown(
            f"""
            <article class="fixture-shell">
              <header class="fixture-head">
                <div>
                  <div class="fixture-kicker">{values["Kickoff (UTC)"]} · Match intelligence</div>
                  <div class="fixture-versus">{values["Fixture"]}</div>
                </div>
                <div class="fixture-top-pick">
                  <span>Model lean</span>
                  <strong>{values["Top outcome"]}</strong>
                </div>
              </header>
              <div class="probability-grid" aria-label="Outcome probabilities">
                <div class="probability-cell"><span class="probability-label">Top probability</span><span class="probability-value">{values["Top probability"]}</span></div>
                <div class="probability-cell"><span class="probability-label">Home</span><span class="probability-value">{values["Home"]}</span></div>
                <div class="probability-cell"><span class="probability-label">Draw</span><span class="probability-value">{values["Draw"]}</span></div>
                <div class="probability-cell"><span class="probability-label">Away</span><span class="probability-value">{values["Away"]}</span></div>
              </div>
              <footer class="fixture-meta">
                <span><strong>xG estimate</strong> {values["Model-estimated goals"]}</span>
                <span><strong>Created</strong> {values["Prediction created (UTC)"]}</span>
                <span><strong>Feature cutoff</strong> {values["Feature cutoff (UTC)"]}</span>
              </footer>
            </article>
            """,
            unsafe_allow_html=True,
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

render_sidebar_brand()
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
    render_page_header(
        "Forecast operations / Overview",
        "Football intelligence, without the guesswork.",
        "Inspect pre-kickoff outcome probabilities, model context and evaluation evidence in one workspace.",
        scope,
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
        render_overview_kpis(cards)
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
    render_page_header(
        "Forecast operations / Fixtures",
        "Upcoming match intelligence.",
        "Compare all three outcome probabilities before kickoff. Every outcome remains visually neutral.",
        scope,
    )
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
    evaluation_bundle = None
    try:
        from models.train import load_model_bundle

        evaluation_bundle = load_model_bundle()
    except (FileNotFoundError, OSError, ValueError) as exc:
        logger.info("Model bundle unavailable for dashboard evaluation: %s", exc)
    render_page_header(
        "Model assurance / Holdout",
        "Frozen chronological evaluation.",
        "The model bundle is the authoritative retrospective artifact; live, backtest and demo rows never enter this report.",
        context="Backtest evidence",
        model_label=(
            str(evaluation_bundle.metadata.get("model_version"))
            if evaluation_bundle is not None
            else "No bundle"
        ),
    )
    if evaluation_bundle is None:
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
        bundle = evaluation_bundle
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
    render_page_header(
        "Forecast operations / Monitoring",
        "Live model monitoring.",
        "Track completed pre-kickoff forecasts without confusing operational monitoring with holdout evidence.",
        scope,
    )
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
    render_page_header(
        "Research notes / Method",
        "How the forecast earns trust.",
        "A transparent view of temporal splits, calibration, data contexts and the limits of the available evidence.",
        scope,
        context="Methodology",
    )
    st.markdown(
        """
        This project treats football forecasting as a temporal sports-analytics problem.

        1. Historical matches are ordered by kickoff time.
        2. Features use information available before each kickoff, including online
           attack/defence and Elo ratings with promoted-team priors.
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
        "Stack: Python, pandas, scikit-learn, SQLAlchemy, FastAPI and Streamlit. "
        "See README.md for setup, data provenance and test commands."
    )
