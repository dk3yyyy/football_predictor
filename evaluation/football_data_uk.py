"""Download, verify and canonicalize football-data.co.uk season files.

football-data.co.uk publishes one CSV per league and season with results, match statistics
and bookmaker odds. This module turns those files into the canonical match frame used by
``features.pipeline`` so retrospective benchmarks need no API key or database.

Completed seasons are pinned by SHA-256. A changed upstream file fails closed unless the
caller explicitly allows unpinned data, in which case the observed hash is reported.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from config.settings import PROJECT_ROOT, REQUEST_TIMEOUT

logger = logging.getLogger(__name__)

BASE_URL = "https://www.football-data.co.uk/mmz4281/{code}/{league}.csv"
SOURCE_NAME = "football-data.co.uk"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "football-data-uk"
# football-data.co.uk publishes kickoff times in UK time for every league.
PROVIDER_TIMEZONE = "Europe/London"
DEFAULT_KICKOFF = "15:00"
LEAGUE_NAMES = {
    "E0": "Premier League",
    "SP1": "La Liga",
    "I1": "Serie A",
    "D1": "Bundesliga",
    "F1": "Ligue 1",
}
# Closing prices are preferred; pre-2019 files only carry pre-match prices.
BOOKMAKER_COLUMN_SETS = (
    ("bet365-closing", ("B365CH", "B365CD", "B365CA")),
    ("pinnacle-closing", ("PSCH", "PSCD", "PSCA")),
    ("bet365-prematch", ("B365H", "B365D", "B365A")),
)
PINNED_SOURCES_PATH = Path(__file__).with_name("pinned_sources.json")


def _load_pins(path: Path = PINNED_SOURCES_PATH) -> dict[tuple[str, int], str]:
    payload = json.loads(path.read_text())
    return {
        (league, int(season)): digest
        for league, seasons in payload["sha256"].items()
        for season, digest in seasons.items()
    }


PINNED_SHA256: dict[tuple[str, int], str] = _load_pins()


class ChecksumMismatch(ValueError):
    """Raised when a downloaded season file differs from its pinned hash."""


@dataclass(frozen=True)
class SeasonFile:
    league: str
    season: int
    url: str
    path: Path
    sha256: str
    pinned: bool


def season_code(season: int) -> str:
    """Return the provider's four-digit season code, e.g. 2022 -> ``2223``."""
    if not 1993 <= season <= 2099:
        raise ValueError("season must be a start year between 1993 and 2099")
    return f"{season % 100:02d}{(season + 1) % 100:02d}"


def season_url(league: str, season: int) -> str:
    if league not in LEAGUE_NAMES:
        raise ValueError(
            f"unsupported league code {league!r}; expected one of {sorted(LEAGUE_NAMES)}"
        )
    return BASE_URL.format(code=season_code(season), league=league)


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def fetch_season(
    league: str,
    season: int,
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    allow_unpinned: bool = False,
    session: requests.Session | None = None,
) -> SeasonFile:
    """Return a verified local copy of one season file, downloading it when absent."""
    url = season_url(league, season)
    destination = Path(cache_dir) / f"{league}_{season_code(season)}.csv"
    expected = PINNED_SHA256.get((league, season))
    if destination.exists():
        payload = destination.read_bytes()
    else:
        response = (session or requests).get(url, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        payload = response.content
    actual = _sha256(payload)
    if expected is not None and actual != expected:
        if not allow_unpinned:
            raise ChecksumMismatch(
                f"{url} has SHA-256 {actual}, expected pinned {expected}. The provider may have "
                "revised the file; rerun with --allow-unpinned to evaluate the new content."
            )
        logger.warning("Using revised content for %s (sha256 %s)", url, actual)
    elif expected is None and not allow_unpinned:
        raise ChecksumMismatch(
            f"{url} has no pinned hash; rerun with --allow-unpinned to evaluate it."
        )
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.tmp")
        temporary.write_bytes(payload)
        temporary.replace(destination)
    return SeasonFile(league, season, url, destination, actual, actual == expected)


def _bookmaker_probabilities(raw: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    for label, columns in BOOKMAKER_COLUMN_SETS:
        if set(columns).issubset(raw.columns):
            odds = raw[list(columns)].apply(pd.to_numeric, errors="coerce")
            if odds.notna().all(axis=1).any():
                implied = 1.0 / odds.where(odds > 1.0)
                normalized = implied.div(implied.sum(axis=1), axis=0)
                normalized.columns = ["bookmaker_home", "bookmaker_draw", "bookmaker_away"]
                return normalized, label
    empty = pd.DataFrame(
        np.nan, index=raw.index, columns=["bookmaker_home", "bookmaker_draw", "bookmaker_away"]
    )
    return empty, "unavailable"


def _market_probabilities(raw: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Normalized Bet365 pre-closing odds: collected before kickoff, usable as model inputs.

    The provider collects these on Friday afternoons for weekend games and Tuesday
    afternoons for midweek games. Closing odds stay benchmark-only.
    """
    columns = ["market_home", "market_draw", "market_away"]
    if {"B365H", "B365D", "B365A"}.issubset(raw.columns):
        odds = raw[["B365H", "B365D", "B365A"]].apply(pd.to_numeric, errors="coerce")
        implied = 1.0 / odds.where(odds > 1.0)
        normalized = implied.div(implied.sum(axis=1), axis=0)
        normalized.columns = columns
        return normalized, "bet365-preclosing"
    return pd.DataFrame(np.nan, index=raw.index, columns=columns), "unavailable"


def parse_season(payload: bytes | str | Path, *, league: str, season: int) -> pd.DataFrame:
    """Convert one provider CSV into canonical finished-match rows with UTC kickoffs."""
    if isinstance(payload, Path):
        payload = payload.read_bytes()
    if isinstance(payload, bytes):
        payload = payload.decode("utf-8-sig", errors="replace")
    raw = pd.read_csv(io.StringIO(payload))
    raw.columns = [str(column).strip().lstrip("\ufeff") for column in raw.columns]
    required = {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"}
    if missing := required - set(raw.columns):
        raise ValueError(f"{league} {season} file is missing columns: {sorted(missing)}")
    raw = raw.dropna(subset=sorted(required)).reset_index(drop=True)
    if raw.empty:
        raise ValueError(f"{league} {season} file has no completed matches")

    times = raw["Time"].fillna(DEFAULT_KICKOFF) if "Time" in raw else DEFAULT_KICKOFF
    local = pd.to_datetime(
        raw["Date"].astype(str).str.strip() + " " + pd.Series(times, index=raw.index).astype(str),
        dayfirst=True,
        format="mixed",
        errors="raise",
    )
    kickoffs = local.dt.tz_localize(
        PROVIDER_TIMEZONE, ambiguous=True, nonexistent="shift_forward"
    ).dt.tz_convert("UTC")
    home_goals = pd.to_numeric(raw["FTHG"], errors="raise").astype(int)
    away_goals = pd.to_numeric(raw["FTAG"], errors="raise").astype(int)
    home_team = raw["HomeTeam"].astype(str).str.strip()
    away_team = raw["AwayTeam"].astype(str).str.strip()
    bookmaker, bookmaker_source = _bookmaker_probabilities(raw)
    market, market_source = _market_probabilities(raw)
    frame = pd.DataFrame(
        {
            "source": SOURCE_NAME,
            "match_id": [
                f"{league}-{season_code(season)}-{kickoff:%Y%m%d}-{home}-{away}"
                for kickoff, home, away in zip(kickoffs, home_team, away_team, strict=True)
            ],
            "utc_date": kickoffs,
            "home_team_name": home_team,
            "away_team_name": away_team,
            "status": "FINISHED",
            "home_goals_ft": home_goals,
            "away_goals_ft": away_goals,
            "winner": np.select(
                [home_goals > away_goals, home_goals < away_goals],
                ["HOME_TEAM", "AWAY_TEAM"],
                default="DRAW",
            ),
            "competition_id": league,
            "competition_name": LEAGUE_NAMES.get(league, league),
            "season": season,
            "bookmaker_source": bookmaker_source,
            "market_source": market_source,
        }
    )
    return pd.concat([frame, bookmaker, market], axis=1)


def load_seasons(
    league: str,
    seasons: list[int],
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    allow_unpinned: bool = False,
) -> tuple[pd.DataFrame, list[SeasonFile]]:
    """Fetch, verify and concatenate several seasons for one league."""
    files = [
        fetch_season(league, season, cache_dir=cache_dir, allow_unpinned=allow_unpinned)
        for season in seasons
    ]
    frames = [parse_season(item.path, league=league, season=item.season) for item in files]
    return pd.concat(frames, ignore_index=True), files
