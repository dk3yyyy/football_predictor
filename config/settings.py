from __future__ import annotations

import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

# Load any variables from .env file securely
load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ====================
# Global Configurations
# ====================

MIN_SEASON = 1900
MAX_SEASON = 2100

# Public/API defaults and hard resource ceilings. Keep these fixed so OpenAPI,
# Pydantic payload validation, and internal callers share the same contract.
DEFAULT_API_PAGE_SIZE = 50
MAX_API_PAGE_SIZE = 100
MAX_API_OFFSET = 10_000
MAX_DATE_RANGE_DAYS = 366
MAX_PREDICTION_BATCH_SIZE = 100
MAX_BACKFILL_SEASONS = 10
# Live inference fails closed above this ceiling until temporal feature state is checkpointed.
# Feature building is linear in history size: ~3 s for 21,600 matches (five leagues, 12 seasons).
MAX_FEATURE_HISTORY_MATCHES = 50_000


def season_start_year(today: date | None = None, rollover_month: int = 7) -> int:
    """Return the start year for the football season containing ``today``."""
    if not 1 <= rollover_month <= 12:
        raise ValueError("rollover_month must be between 1 and 12")
    resolved_today = today or date.today()
    return (
        resolved_today.year if resolved_today.month >= rollover_month else resolved_today.year - 1
    )


def _validated_season(value: str, variable_name: str) -> int:
    try:
        season = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{variable_name} must contain integer season start years") from exc
    if not MIN_SEASON <= season <= MAX_SEASON:
        raise ValueError(f"{variable_name} season must be between {MIN_SEASON} and {MAX_SEASON}")
    return season


def parse_current_season(value: str | None, today: date | None = None) -> int:
    """Resolve an optional current-season override or derive it from ``today``."""
    if value is None:
        return season_start_year(today)
    if not value.strip():
        raise ValueError("FOOTBALL_CURRENT_SEASON must not be empty")
    return _validated_season(value.strip(), "FOOTBALL_CURRENT_SEASON")


def parse_seasons(value: str | None, current_season: int) -> list[int]:
    """Resolve a season list override or a three-season default window."""
    if value is None:
        return list(range(current_season - 2, current_season + 1))
    if not value.strip():
        raise ValueError("FOOTBALL_SEASONS must not be empty")
    seasons = [
        _validated_season(item.strip(), "FOOTBALL_SEASONS")
        for item in value.split(",")
        if item.strip()
    ]
    if not seasons or len(seasons) != len(value.split(",")):
        raise ValueError("FOOTBALL_SEASONS must be a comma-separated list of season start years")
    if len(set(seasons)) != len(seasons):
        raise ValueError("FOOTBALL_SEASONS must not contain duplicates")
    if len(seasons) > MAX_BACKFILL_SEASONS:
        raise ValueError(f"FOOTBALL_SEASONS must contain at most {MAX_BACKFILL_SEASONS} seasons")
    return seasons


CURRENT_SEASON = parse_current_season(os.getenv("FOOTBALL_CURRENT_SEASON"))
SEASONS = parse_seasons(os.getenv("FOOTBALL_SEASONS"), CURRENT_SEASON)


def default_database_url() -> str:
    return f"sqlite:///{PROJECT_ROOT / 'db' / 'football_predictor.db'}"


DATABASE_URL = os.getenv("DATABASE_URL", default_database_url())

# Dictionary of Custom League Keys (used internally) mapped to external API codes.
LEAGUES = {
    "premier_league": "PL",
    "la_liga": "PD",
    "serie_a": "SA",
    "bundesliga": "BL1",
    "ligue_1": "FL1",
}

# ====================
# Base Scraper Settings
# ====================

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/114.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/114.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:109.0) Gecko/20100101 Firefox/115.0",
]
REQUEST_TIMEOUT = 15
MAX_RETRIES = 3
RETRY_BACKOFF = 2.0
USE_PROXY = False
PROXY_URL = os.getenv("PROXY_URL", "")
LOG_LEVEL = "INFO"

# ====================
# Football-Data API Settings
# ====================

FOOTBALL_DATA_API_KEY = os.getenv("FOOTBALL_DATA_API_KEY", "")
FOOTBALL_DATA_BASE_URL = "https://api.football-data.org/v4"
FOOTBALL_DATA_RATE_LIMIT = 10
FOOTBALL_DATA_RATE_WINDOW = 60.0

# ====================
# FBref Settings
# ====================

FBREF_BASE_URL = "https://fbref.com/en"
# FBref restricts scraping heavily
FBREF_DELAY_MIN = 3.0
FBREF_DELAY_MAX = 6.0

FBREF_COMPETITIONS = {
    "premier_league": 9,
    "la_liga": 12,
    "serie_a": 11,
    "bundesliga": 20,
    "ligue_1": 13,
}

# ====================
# Soccerway & Injuries Settings
# ====================

SOCCERWAY_BASE_URL = "https://int.soccerway.com"
SOCCERWAY_DELAY_MIN = 2.0
SOCCERWAY_DELAY_MAX = 5.0

# ====================
# Oddsportal Settings
# ====================

ODDSPORTAL_BASE_URL = "https://www.oddsportal.com"
ODDSPORTAL_DELAY_MIN = 3.0
ODDSPORTAL_DELAY_MAX = 6.0

# ====================
# Scheduler Settings
# ====================

SCHEDULE = {
    "fixtures": "0 2 * * *",  # Every day at 02:00 UTC
    "results": "0 4 * * *",  # Every day at 04:00 UTC
    "squad_stats": "0 6 * * 1",  # Every Monday at 06:00 UTC
    "injuries": "0 8 * * *",  # Every day at 08:00 UTC
    "odds": "0 10 * * *",  # Every day at 10:00 UTC
}
