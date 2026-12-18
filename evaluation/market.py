"""Pre-registered experiment: does the model add information to pre-match odds?

Implements `docs/evaluation/v5-market-preregistration.md` exactly. Candidates:

- C0: trainer 4.x unchanged;
- C1: normalized Bet365 pre-closing odds;
- C2: multinomial logistic stack on market log-odds plus rating features;
- C3: trainer 4.x with market log-odds appended to the classifier's inputs.

Closing odds are a benchmark only. Development folds select; 2025-26 is reported as
post-selection information, not a sealed test.

    python -m evaluation.market --output-dir docs/evaluation
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from evaluation.football_data_uk import DEFAULT_CACHE_DIR, load_seasons
from evaluation.rolling import (
    BOOKMAKER_COLUMNS,
    build_feature_frame,
    paired_bootstrap,
    per_match_log_loss,
    season_label,
)
from models.train import (
    LABEL_MAP,
    MODEL_FEATURES,
    MODEL_VERSION,
    TemporalSplit,
    _row_key_hash,
    fit_and_evaluate_split,
)

LEAGUES = ("E0", "SP1", "I1", "D1", "F1")
HISTORY_START = 2019
DEVELOPMENT_SEASONS = (2022, 2023, 2024)
POST_SELECTION_SEASONS = (2025,)
# Probability order follows LABEL_MAP: away, draw, home.
MARKET_COLUMNS = ["market_away", "market_draw", "market_home"]
MARKET_FEATURES = ["market_home_away_logit", "market_draw_logit"]
STACK_FEATURES = [
    *MARKET_FEATURES,
    "rating_goal_log_ratio",
    "log_rating_home_goals",
    "log_rating_away_goals",
    "rating_elo_home_expectancy",
]
CANDIDATES = ("C0", "C1", "C2", "C3")


def add_market_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Derive the pre-registered inputs from pre-closing market probabilities."""
    result = frame.copy()
    home = result["market_home"].clip(1e-6, 1 - 1e-6)
    away = result["market_away"].clip(1e-6, 1 - 1e-6)
    draw = result["market_draw"].clip(1e-6, 1 - 1e-6)
    result["market_home_away_logit"] = np.log(home / away)
    result["market_draw_logit"] = np.log(draw / (1.0 - draw))
    result["log_rating_home_goals"] = np.log(result["rating_home_goals"].clip(lower=0.05))
    result["log_rating_away_goals"] = np.log(result["rating_away_goals"].clip(lower=0.05))
    return result


def market_stack() -> Pipeline:
    """C2: the pre-registered market-aware stack (C=1.0, standardized inputs)."""
    return Pipeline(
        [("scaler", StandardScaler()), ("model", LogisticRegression(C=1.0, max_iter=5000))]
    )


def _labels(frame: pd.DataFrame) -> np.ndarray:
    return frame["winner"].map(LABEL_MAP).astype(int).to_numpy()


def evaluate_league(league: str, cache_dir: Path) -> list[dict[str, Any]]:
    """Return one record per scored match with every candidate's probabilities."""
    seasons = list(range(HISTORY_START, max(POST_SELECTION_SEASONS) + 1))
    matches, _ = load_seasons(league, seasons, cache_dir=cache_dir)
    features = add_market_features(build_feature_frame(matches))
    priced = features[MARKET_COLUMNS].notna().all(axis=1)
    closing_priced = features[BOOKMAKER_COLUMNS].notna().all(axis=1)
    records: list[dict[str, Any]] = []
    season = features["season"].astype(int)
    for test_season in (*DEVELOPMENT_SEASONS, *POST_SELECTION_SEASONS):
        train = features.loc[season <= test_season - 2].reset_index(drop=True)
        calibration = features.loc[season == test_season - 1].reset_index(drop=True)
        test = features.loc[season == test_season].reset_index(drop=True)
        split = TemporalSplit(train, calibration, test, _row_key_hash(test["row_key"]))
        c0 = fit_and_evaluate_split(split).test_probabilities
        c3 = fit_and_evaluate_split(split, MODEL_FEATURES + MARKET_FEATURES).test_probabilities

        history = features.loc[(season <= test_season - 1) & priced]
        stack = market_stack().fit(history[STACK_FEATURES], _labels(history))
        test_priced = priced.loc[season == test_season].to_numpy()
        test_closing = closing_priced.loc[season == test_season].to_numpy()
        c2 = np.full((len(test), 3), np.nan)
        c2[test_priced] = stack.predict_proba(test.loc[test_priced, STACK_FEATURES])

        labels = _labels(test)
        for index in np.flatnonzero(test_priced):
            records.append(
                {
                    "league": league,
                    "season": test_season,
                    "split": "development"
                    if test_season in DEVELOPMENT_SEASONS
                    else "post-selection",
                    "row_key": test.loc[index, "row_key"],
                    "label": int(labels[index]),
                    "C0": c0[index].tolist(),
                    "C1": test.loc[index, MARKET_COLUMNS].to_numpy(dtype=float).tolist(),
                    "C2": c2[index].tolist(),
                    "C3": c3[index].tolist(),
                    "closing": test.loc[index, BOOKMAKER_COLUMNS].to_numpy(dtype=float).tolist()
                    if test_closing[index]
                    else None,
                }
            )
        unpriced = int((~test_priced).sum())
        if unpriced:
            records.append({"league": league, "season": test_season, "excluded_unpriced": unpriced})
    return records


def _scores(rows: list[dict[str, Any]], name: str) -> dict[str, float]:
    labels = np.array([row["label"] for row in rows])
    probabilities = np.array([row[name] for row in rows], dtype=float)
    onehot = np.eye(3)[labels]
    return {
        "log_loss": float(per_match_log_loss(labels, probabilities).mean()),
        "accuracy": float((probabilities.argmax(axis=1) == labels).mean()),
        "multiclass_brier": float(((probabilities - onehot) ** 2).sum(axis=1).mean()),
    }


def _difference(rows: list[dict[str, Any]], a: str, b: str) -> dict[str, Any]:
    labels = np.array([row["label"] for row in rows])
    loss = {
        name: per_match_log_loss(labels, np.array([row[name] for row in rows], dtype=float))
        for name in (a, b)
    }
    return paired_bootstrap(loss[a] - loss[b])


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [row for row in records if "label" in row]
    summary: dict[str, Any] = {
        "excluded_unpriced": sum(row.get("excluded_unpriced", 0) for row in records)
    }
    for split in ("development", "post-selection"):
        rows = [row for row in scored if row["split"] == split]
        closing_rows = [row for row in rows if row.get("closing") is not None]
        summary[split] = {
            "matches": len(rows),
            "scores": {
                **{name: _scores(rows, name) for name in CANDIDATES},
                "closing": _scores(closing_rows, "closing"),
            },
            "versus_market_C1": {
                name: _difference(rows, name, "C1") for name in ("C0", "C2", "C3")
            },
            "versus_model_C0": {name: _difference(rows, name, "C0") for name in ("C2", "C3")},
            "versus_closing": {
                name: _difference(closing_rows, name, "closing") for name in CANDIDATES
            },
            "by_league_log_loss": {
                league: {
                    **{
                        name: _scores([row for row in rows if row["league"] == league], name)[
                            "log_loss"
                        ]
                        for name in CANDIDATES
                    },
                    "closing": _scores(
                        [row for row in closing_rows if row["league"] == league], "closing"
                    )["log_loss"],
                }
                for league in LEAGUES
                if any(row["league"] == league for row in rows)
            },
        }
    development = summary["development"]["versus_market_C1"]
    winners = [name for name in ("C2", "C3") if development[name]["ci95_high"] < 0]
    if winners:
        chosen = min(winners, key=lambda name: summary["development"]["scores"][name]["log_loss"])
        summary["decision"] = {
            "outcome": "adopt",
            "candidate": chosen,
            "reason": f"{chosen} beats pre-closing odds on development folds with the 95% interval below zero.",
        }
    else:
        summary["decision"] = {
            "outcome": "no-measurable-gain",
            "candidate": None,
            "reason": "Neither C2 nor C3 beats pre-closing odds with a 95% interval entirely below zero.",
        }
    return summary


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    names = {
        "C0": "C0 model 4.x",
        "C1": "C1 pre-closing odds",
        "C2": "C2 market stack",
        "C3": "C3 model + market inputs",
        "closing": "Closing odds (benchmark)",
    }

    def interval(value: dict[str, Any]) -> str:
        return f"{value['mean_difference']:+.4f} ({value['ci95_low']:+.4f} to {value['ci95_high']:+.4f})"

    lines = [
        "# Market experiment results",
        "",
        f"Pre-registered in [`v5-market-preregistration.md`](v5-market-preregistration.md); trainer "
        f"`{report['trainer_version']}`; generated {report['generated_at_utc']}.",
        "",
        f"**Decision: {summary['decision']['outcome']}.** {summary['decision']['reason']}",
        "",
    ]
    for split, title in (
        ("development", "Development folds (selection)"),
        ("post-selection", "2025-26 (post-selection, not sealed)"),
    ):
        block = summary[split]
        lines += [
            f"## {title}: {block['matches']:,} priced matches",
            "",
            "| Candidate | Log loss | Accuracy | Brier | Minus pre-closing odds (95% CI) | Minus closing odds (95% CI) |",
            "|---|---:|---:|---:|---|---|",
        ]
        for name in (*CANDIDATES, "closing"):
            score = block["scores"][name]
            versus_market = (
                "reference"
                if name == "C1"
                else ("n/a" if name == "closing" else interval(block["versus_market_C1"][name]))
            )
            versus_closing = (
                "reference" if name == "closing" else interval(block["versus_closing"][name])
            )
            lines.append(
                f"| {names[name]} | {score['log_loss']:.4f} | {score['accuracy']:.2%} | "
                f"{score['multiclass_brier']:.4f} | {versus_market} | {versus_closing} |"
            )
        lines += [
            "",
            "| League | " + " | ".join(names[n] for n in (*CANDIDATES, "closing")) + " |",
            "|---|" + "---:|" * 5,
        ]
        for league, values in block["by_league_log_loss"].items():
            lines.append(
                f"| {league} | "
                + " | ".join(f"{values[n]:.4f}" for n in (*CANDIDATES, "closing"))
                + " |"
            )
        lines.append("")
    lines += [
        "Differences are per-match log loss, candidate minus reference, paired bootstrap over "
        "matches; negative means the candidate is better.",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the pre-registered market experiment.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    records = [row for league in LEAGUES for row in evaluate_league(league, args.cache_dir)]
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "trainer_version": MODEL_VERSION,
        "preregistration": "docs/evaluation/v5-market-preregistration.md",
        "development_seasons": [season_label(s) for s in DEVELOPMENT_SEASONS],
        "post_selection_seasons": [season_label(s) for s in POST_SELECTION_SEASONS],
        "summary": summarize(records),
    }
    markdown = render_markdown(report)
    print(markdown)
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "v5-market-experiment.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        (args.output_dir / "v5-market-experiment.md").write_text(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
