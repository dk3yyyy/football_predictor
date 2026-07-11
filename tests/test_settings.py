from __future__ import annotations

import tomllib
from datetime import date
from inspect import signature
from pathlib import Path

import pytest

from config.settings import PROJECT_ROOT as SETTINGS_ROOT
from config.settings import (
    default_database_url,
    parse_current_season,
    parse_seasons,
    season_start_year,
)
from scrapers.fbref import FBrefScraper
from scrapers.football_data import FootballDataScraper

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_python_dotenv_is_a_declared_runtime_dependency() -> None:
    with (PROJECT_ROOT / "pyproject.toml").open("rb") as pyproject_file:
        dependencies = tomllib.load(pyproject_file)["project"]["dependencies"]

    assert any(dependency.startswith("python-dotenv") for dependency in dependencies)


def test_default_database_path_is_project_rooted() -> None:
    expected = SETTINGS_ROOT / "db" / "football_predictor.db"
    assert default_database_url() == f"sqlite:///{expected}"


@pytest.mark.parametrize(
    ("today", "expected"),
    [
        (date(2026, 6, 30), 2025),
        (date(2026, 7, 1), 2026),
    ],
)
def test_season_start_year_uses_july_rollover(today: date, expected: int) -> None:
    assert season_start_year(today) == expected


def test_current_season_override_takes_precedence() -> None:
    assert parse_current_season("2023", today=date(2026, 7, 1)) == 2023


@pytest.mark.parametrize("value", ["twenty-twenty-six", "1899", "2101", ""])
def test_current_season_override_rejects_invalid_values(value: str) -> None:
    with pytest.raises(ValueError, match="FOOTBALL_CURRENT_SEASON"):
        parse_current_season(value, today=date(2026, 7, 1))


def test_default_seasons_are_deterministic_three_season_window() -> None:
    assert parse_seasons(None, current_season=2026) == [2024, 2025, 2026]


def test_explicit_seasons_override_default_window() -> None:
    assert parse_seasons("2021, 2023, 2025", current_season=2026) == [2021, 2023, 2025]


@pytest.mark.parametrize("value", ["", "2024,banana", "1899,2024", "2024,2024"])
def test_seasons_override_rejects_invalid_values(value: str) -> None:
    with pytest.raises(ValueError, match="FOOTBALL_SEASONS"):
        parse_seasons(value, current_season=2026)


@pytest.mark.parametrize(
    ("scraper_type", "method_name"),
    [
        (FootballDataScraper, "scrape_fixtures"),
        (FootballDataScraper, "scrape_results"),
        (FootballDataScraper, "scrape_standings"),
        (FBrefScraper, "scrape_xg_stats"),
        (FBrefScraper, "scrape_possession_stats"),
        (FBrefScraper, "scrape_defensive_stats"),
        (FBrefScraper, "scrape_all_stats"),
    ],
)
def test_live_scraper_season_is_resolved_at_call_time(scraper_type: type, method_name: str) -> None:
    assert signature(getattr(scraper_type, method_name)).parameters["season"].default is None
