"""Rolling-origin retrospective benchmark against bookmaker closing probabilities.

Each fold trains on every season from ``history_start`` up to two seasons before the test
season, calibrates on the season immediately before it, and scores the untouched test
season once. Features are built in one chronological pass, so every row only sees results
with earlier kickoffs. Fitting goes through ``models.train.fit_and_evaluate_split``, the
same function the production trainer uses.

Example::

    python -m evaluation.rolling --league E0 --history-start 2019 \\
        --test-seasons 2022 2023 2024 2025 --output-dir docs/evaluation
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from db.database import Database
from evaluation.football_data_uk import (
    DEFAULT_CACHE_DIR,
    LEAGUE_NAMES,
    SeasonFile,
    load_seasons,
    season_code,
)
from features.pipeline import FeaturePipeline
from models.train import (
    LABEL_MAP,
    MODEL_NAME,
    MODEL_VERSION,
    TemporalSplit,
    _row_key_hash,
    compute_classification_metrics,
    fit_and_evaluate_split,
)

logger = logging.getLogger(__name__)
BOOKMAKER_COLUMNS = ["bookmaker_away", "bookmaker_draw", "bookmaker_home"]
SUMMARY_METRICS = ("accuracy", "log_loss", "multiclass_brier")
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261218
PROBABILITY_FLOOR = 1e-15


def per_match_log_loss(labels: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    """Negative log probability of the observed outcome for each match."""
    clipped = np.clip(np.asarray(probabilities, dtype=float), PROBABILITY_FLOOR, 1.0)
    clipped = clipped / clipped.sum(axis=1, keepdims=True)
    return -np.log(clipped[np.arange(len(labels)), np.asarray(labels, dtype=int)])


def paired_bootstrap(
    differences: np.ndarray,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float | int]:
    """Percentile interval for the mean of per-match differences (A minus B, same matches).

    Resampling matches keeps the comparison paired, which is much tighter than comparing
    two independently estimated log-loss figures.
    """
    values = np.asarray(differences, dtype=float)
    if values.size == 0:
        raise ValueError("paired bootstrap needs at least one difference")
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, values.size, size=(resamples, values.size))].mean(axis=1)
    return {
        "mean_difference": float(values.mean()),
        "ci95_low": float(np.percentile(means, 2.5)),
        "ci95_high": float(np.percentile(means, 97.5)),
        "matches": int(values.size),
        "resamples": resamples,
        "seed": seed,
    }


@dataclass(frozen=True)
class BenchmarkConfig:
    league: str
    history_start: int
    test_seasons: tuple[int, ...]
    cache_dir: Path = DEFAULT_CACHE_DIR
    allow_unpinned: bool = False

    def __post_init__(self) -> None:
        if not self.test_seasons:
            raise ValueError("at least one test season is required")
        if min(self.test_seasons) - self.history_start < 2:
            raise ValueError(
                "each test season needs at least one training and one calibration season"
            )
        if len(set(self.test_seasons)) != len(self.test_seasons):
            raise ValueError("test seasons must be unique")

    @property
    def seasons(self) -> list[int]:
        return list(range(self.history_start, max(self.test_seasons) + 1))


def season_label(season: int) -> str:
    return f"{season}-{(season + 1) % 100:02d}"


def build_feature_frame(matches: pd.DataFrame) -> pd.DataFrame:
    """Build as-of features for a canonical match frame without touching any database."""
    return FeaturePipeline(Database("sqlite://")).build_features(matches)


def _labels(frame: pd.DataFrame) -> np.ndarray:
    return frame["winner"].map(LABEL_MAP).astype(int).to_numpy()


def _bookmaker_metrics(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any] | None:
    priced = test[BOOKMAKER_COLUMNS].notna().all(axis=1)
    if not priced.any():
        return None
    metrics = compute_classification_metrics(
        _labels(train), _labels(test.loc[priced]), test.loc[priced, BOOKMAKER_COLUMNS].to_numpy()
    )
    metrics["priced_coverage"] = float(priced.mean())
    metrics["sources"] = sorted(test.loc[priced, "bookmaker_source"].astype(str).unique().tolist())
    return metrics


def _compact(metrics: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "sample_count",
        "accuracy",
        "accuracy_sample_count",
        "abstention_count",
        "log_loss",
        "multiclass_brier",
        "majority_accuracy",
        "prior_log_loss",
        "prior_multiclass_brier",
        "class_support",
        "calibration",
    )
    return {key: metrics[key] for key in keys if key in metrics}


def evaluate_fold(features: pd.DataFrame, test_season: int, history_start: int) -> dict[str, Any]:
    """Train on earlier seasons, calibrate on the previous season and score ``test_season``."""
    season = features["season"].astype(int)
    train = features.loc[(season >= history_start) & (season <= test_season - 2)]
    calibration = features.loc[season == test_season - 1]
    test = features.loc[season == test_season]
    if train.empty or calibration.empty or test.empty:
        raise ValueError(f"fold for {season_label(test_season)} has an empty window")
    if not (
        train["utc_date"].max() < calibration["utc_date"].min()
        and calibration["utc_date"].max() < test["utc_date"].min()
    ):
        raise ValueError(f"fold for {season_label(test_season)} is not strictly chronological")
    split = TemporalSplit(
        train.reset_index(drop=True),
        calibration.reset_index(drop=True),
        test.reset_index(drop=True),
        _row_key_hash(test["row_key"]),
    )
    fitted = fit_and_evaluate_split(split)
    labels = _labels(split.test)
    model_losses = per_match_log_loss(labels, fitted.test_probabilities)
    bookmaker = _bookmaker_metrics(train, test)
    gap: dict[str, Any] | None = None
    if bookmaker is not None:
        priced = split.test[BOOKMAKER_COLUMNS].notna().all(axis=1).to_numpy()
        bookmaker_losses = per_match_log_loss(
            labels[priced], split.test.loc[priced, BOOKMAKER_COLUMNS].to_numpy()
        )
        differences = model_losses[priced] - bookmaker_losses
        gap = {**paired_bootstrap(differences), "differences": differences}
    return {
        "name": f"test-{season_label(test_season)}",
        "train_seasons": [season_label(value) for value in sorted(train["season"].unique())],
        "calibration_season": season_label(test_season - 1),
        "test_season": season_label(test_season),
        "train_rows": len(train),
        "calibration_rows": len(calibration),
        "test_rows": len(test),
        "train_end": train["utc_date"].max().isoformat(),
        "test_start": test["utc_date"].min().isoformat(),
        "test_end": test["utc_date"].max().isoformat(),
        "holdout_row_key_hash": split.holdout_hash,
        "model": _compact(fitted.metrics),
        "classifier_only": _compact(fitted.metrics["classifier_only"]),
        "poisson_only": _compact(fitted.metrics["poisson_only"]),
        "bookmaker": bookmaker,
        "model_minus_bookmaker_log_loss": gap,
    }


def _weighted(folds: list[dict[str, Any]], component: str, metric: str) -> float | None:
    pairs: list[tuple[float, int]] = []
    for fold in folds:
        block = fold.get(component)
        if not block or block.get(metric) is None:
            return None
        weight = block["accuracy_sample_count"] if metric == "accuracy" else block["sample_count"]
        pairs.append((float(block[metric]), int(weight)))
    total = sum(weight for _, weight in pairs)
    return sum(value * weight for value, weight in pairs) / total if total else None


def summarize(folds: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"total_test_rows": sum(fold["test_rows"] for fold in folds)}
    differences = [
        gap["differences"]
        for fold in folds
        if (gap := fold.get("model_minus_bookmaker_log_loss")) and "differences" in gap
    ]
    summary["model_minus_bookmaker_log_loss"] = (
        paired_bootstrap(np.concatenate(differences))
        if differences and len(differences) == len(folds)
        else None
    )
    for component in ("model", "classifier_only", "poisson_only", "bookmaker"):
        summary[component] = {
            metric: _weighted(folds, component, metric) for metric in SUMMARY_METRICS
        }
    summary["baselines"] = {
        "majority_accuracy": _weighted(folds, "model", "majority_accuracy"),
        "prior_log_loss": _weighted(folds, "model", "prior_log_loss"),
        "prior_multiclass_brier": _weighted(folds, "model", "prior_multiclass_brier"),
    }
    summary["folds_beating_bookmaker_log_loss"] = sum(
        1
        for fold in folds
        if fold["bookmaker"] and fold["model"]["log_loss"] < fold["bookmaker"]["log_loss"]
    )
    summary["folds_beating_prior_log_loss"] = sum(
        1 for fold in folds if fold["model"]["log_loss"] < fold["model"]["prior_log_loss"]
    )
    return summary


def run_benchmark(
    config: BenchmarkConfig,
    *,
    loader: Callable[..., tuple[pd.DataFrame, list[SeasonFile]]] = load_seasons,
) -> dict[str, Any]:
    matches, files = loader(
        config.league,
        config.seasons,
        cache_dir=config.cache_dir,
        allow_unpinned=config.allow_unpinned,
    )
    features = build_feature_frame(matches)
    folds = [
        evaluate_fold(features, season, config.history_start) for season in config.test_seasons
    ]
    summary = summarize(folds)
    for fold in folds:  # per-match arrays feed the pooled interval but are not reported
        if fold.get("model_minus_bookmaker_log_loss"):
            fold["model_minus_bookmaker_log_loss"].pop("differences", None)
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": MODEL_NAME,
        "trainer_version": MODEL_VERSION,
        "league": config.league,
        "league_name": LEAGUE_NAMES.get(config.league, config.league),
        "protocol": (
            "Expanding-window season folds: train from the history start to two seasons "
            "before the test season, calibrate on the previous season, score the test season once."
        ),
        "history_start": season_label(config.history_start),
        "sources": [
            {
                "season": season_label(item.season),
                "url": item.url,
                "sha256": item.sha256,
                "pinned": item.pinned,
                "rows": int((matches["season"] == item.season).sum()),
            }
            for item in files
        ],
        "folds": folds,
        "summary": summary,
    }


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2%}"


def _num(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _interval(gap: dict[str, Any] | None) -> str:
    if not gap:
        return "n/a"
    return f"{gap['mean_difference']:+.4f} ({gap['ci95_low']:+.4f} to {gap['ci95_high']:+.4f})"


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        f"# {report['league_name']} rolling-origin benchmark",
        "",
        f"Model `{report['model_name']}` trainer `{report['trainer_version']}`; "
        f"history from {report['history_start']}; generated {report['generated_at_utc']}.",
        "",
        report["protocol"],
        "",
        "| Test season | Rows | Model acc / LL / Brier | Rating-Poisson LL | Bookmaker acc / LL / Brier | Model − bookmaker LL (95% CI) |",
        "|---|---:|---|---:|---|---|",
    ]
    for fold in report["folds"]:
        model, poisson, book = fold["model"], fold["poisson_only"], fold["bookmaker"] or {}
        lines.append(
            f"| {fold['test_season']} | {fold['test_rows']} | "
            f"{_pct(model['accuracy'])} / {_num(model['log_loss'])} / {_num(model['multiclass_brier'])} | "
            f"{_num(poisson['log_loss'])} | "
            f"{_pct(book.get('accuracy'))} / {_num(book.get('log_loss'))} / "
            f"{_num(book.get('multiclass_brier'))} | "
            f"{_interval(fold.get('model_minus_bookmaker_log_loss'))} |"
        )
    model, book, base = summary["model"], summary["bookmaker"], summary["baselines"]
    lines += [
        f"| **Weighted** | {summary['total_test_rows']} | "
        f"**{_pct(model['accuracy'])} / {_num(model['log_loss'])} / {_num(model['multiclass_brier'])}** | "
        f"{_num(summary['poisson_only']['log_loss'])} | "
        f"{_pct(book['accuracy'])} / {_num(book['log_loss'])} / {_num(book['multiclass_brier'])} | "
        f"{_interval(summary.get('model_minus_bookmaker_log_loss'))} |",
        "",
        "Intervals are paired bootstrap percentiles over matches; positive means the model's "
        "log loss is worse than the bookmaker's on the same matches.",
        "",
        f"Baselines: majority-class accuracy {_pct(base['majority_accuracy'])}, "
        f"training-prior log loss {_num(base['prior_log_loss'])}, "
        f"training-prior Brier {_num(base['prior_multiclass_brier'])}.",
        "",
        "## Sources",
        "",
        "| Season | Rows | SHA-256 | Pinned |",
        "|---|---:|---|---|",
    ]
    lines += [
        f"| [{item['season']}]({item['url']}) | {item['rows']} | `{item['sha256']}` | "
        f"{'yes' if item['pinned'] else 'no'} |"
        for item in report["sources"]
    ]
    return "\n".join(lines) + "\n"


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--league", default="E0", choices=sorted(LEAGUE_NAMES))
    parser.add_argument("--history-start", type=int, default=2019)
    parser.add_argument("--test-seasons", type=int, nargs="+", default=[2022, 2023, 2024, 2025])
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--allow-unpinned", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    config = BenchmarkConfig(
        league=args.league,
        history_start=args.history_start,
        test_seasons=tuple(args.test_seasons),
        cache_dir=args.cache_dir,
        allow_unpinned=args.allow_unpinned,
    )
    report = run_benchmark(config)
    markdown = render_markdown(report)
    print(markdown)
    if args.output_dir is not None:
        stem = (
            f"{args.league.lower()}-rolling-{season_code(config.history_start)}-"
            f"{'-'.join(season_code(season) for season in config.test_seasons)}"
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / f"{stem}.json").write_text(json.dumps(report, indent=2) + "\n")
        (args.output_dir / f"{stem}.md").write_text(markdown)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(main())
