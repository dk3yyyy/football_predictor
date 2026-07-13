from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
from sqlalchemy import text

import scheduler as scheduler_module
from config import settings
from db.database import Database
from db.migrations import migrate_database
from scheduler import (
    JobExecutionError,
    JobResult,
    build_scheduler,
    job_fixtures,
    job_results,
    job_squad_stats,
    on_job_error,
    run_job,
)


class RecordingDatabase:
    def __init__(self) -> None:
        self.matches: list[dict] = []
        self.xg: list[dict] = []
        self.possession: list[dict] = []
        self.defense: list[dict] = []

    def upsert_matches(self, records: list[dict]) -> int:
        self.matches.extend(records)
        return len(records)

    def insert_xg_stats(self, records: list[dict]) -> int:
        self.xg.extend(records)
        return len(records)

    def insert_possession_stats(self, records: list[dict]) -> int:
        self.possession.extend(records)
        return len(records)

    def insert_defensive_stats(self, records: list[dict]) -> int:
        self.defense.extend(records)
        return len(records)

    def insert_squad_stats(self, stats: dict[str, list[dict]]) -> int:
        return (
            self.insert_xg_stats(stats.get("xg", []))
            + self.insert_possession_stats(stats.get("possession", []))
            + self.insert_defensive_stats(stats.get("defense", []))
        )


class FixtureScraper:
    def scrape_fixtures(self, league_key: str, days_ahead: int) -> list[dict]:
        assert days_ahead == 14
        return [{"match_id": 1}] if league_key == "premier_league" else []


class PartialFixtureScraper(FixtureScraper):
    def scrape_fixtures(self, league_key: str, days_ahead: int) -> list[dict]:
        if league_key == "serie_a":
            raise RuntimeError("upstream timeout")
        return super().scrape_fixtures(league_key, days_ahead)


class InvalidResultScraper:
    def scrape_results(self, league_key: str, days_back: int) -> list[dict]:
        return [{"match_id": 1, "source": "fixture", "winner": "CANCELLED"}]


class PartialStatsScraper:
    def scrape_all_stats(self, league_key: str, season: int) -> dict[str, list[dict]]:
        assert season == 2026
        if league_key == "serie_a":
            raise RuntimeError("upstream timeout")
        return {
            "xg": [{"team_name": league_key}],
            "possession": [],
            "defense": [],
        }


class RecordingStatsScraper:
    def __init__(self) -> None:
        self.seasons: list[int] = []

    def scrape_all_stats(self, league_key: str, season: int) -> dict[str, list[dict]]:
        self.seasons.append(season)
        return {"xg": [], "possession": [], "defense": []}


def test_fixture_job_returns_observable_counts() -> None:
    result = job_fixtures(
        RecordingDatabase(),
        FixtureScraper(),
        leagues={"premier_league": "PL", "serie_a": "SA"},
    )

    assert result == JobResult(
        job_name="fixtures",
        attempted=2,
        succeeded=2,
        failed=0,
        rows_written=1,
        failures=(),
    )


def test_fixture_job_resolves_leagues_when_the_job_runs(monkeypatch) -> None:
    monkeypatch.setattr(settings, "LEAGUES", {"serie_a": "SA"})

    result = job_fixtures(RecordingDatabase(), FixtureScraper())

    assert result.attempted == 1
    assert result.rows_written == 0


def test_fixture_job_raises_observable_partial_failure() -> None:
    with pytest.raises(JobExecutionError) as caught:
        job_fixtures(
            RecordingDatabase(),
            PartialFixtureScraper(),
            leagues={"premier_league": "PL", "serie_a": "SA"},
        )

    assert caught.value.result.succeeded == 1
    assert caught.value.result.failed == 1
    assert caught.value.result.failures == ("serie_a",)


def test_result_job_surfaces_invalid_upstream_outcomes(monkeypatch) -> None:
    class RejectingDatabase(RecordingDatabase):
        def persist_results_and_reconcile(self, records: list[dict]) -> int:
            raise ValueError("actual_winner is invalid")

    monkeypatch.setattr(scheduler_module, "_backfill_match_details", lambda *_args: (0, ()))

    with pytest.raises(JobExecutionError) as caught:
        job_results(
            RejectingDatabase(),
            InvalidResultScraper(),
            leagues={"premier_league": "PL"},
        )

    assert caught.value.result.failed == 1
    assert caught.value.result.failures == ("premier_league",)


def test_squad_stats_partial_failure_is_raised_with_result() -> None:
    with pytest.raises(JobExecutionError) as caught:
        job_squad_stats(
            RecordingDatabase(),
            PartialStatsScraper(),
            leagues={"premier_league": "PL", "serie_a": "SA"},
            season=2026,
        )

    assert caught.value.result.attempted == 2
    assert caught.value.result.succeeded == 1
    assert caught.value.result.failed == 1
    assert caught.value.result.failures == ("serie_a",)


def test_squad_stats_resolves_current_season_when_the_job_runs(monkeypatch) -> None:
    scraper = RecordingStatsScraper()
    configured_values: list[str | None] = []
    monkeypatch.setenv("FOOTBALL_CURRENT_SEASON", "2031")

    def parse_current_season(value: str | None) -> int:
        configured_values.append(value)
        return 2031

    monkeypatch.setattr(
        settings,
        "parse_current_season",
        parse_current_season,
    )

    job_squad_stats(
        RecordingDatabase(),
        scraper,
        leagues={"premier_league": "PL"},
    )

    assert scraper.seasons == [2031]
    assert configured_values == ["2031"]


def test_scheduler_jobs_are_non_overlapping_coalesced_and_replaceable() -> None:
    scheduler = build_scheduler(
        jobs={"fixtures": lambda: JobResult("fixtures", 0, 0, 0, 0)},
        schedule={"fixtures": "0 2 * * *"},
        misfire_grace_time=300,
    )

    job = scheduler.get_job("fixtures")
    assert job is not None
    assert job.max_instances == 1
    assert job.coalesce is True
    assert job.misfire_grace_time == 300


def test_database_lease_excludes_other_owners_and_recovers_after_expiry(tmp_path) -> None:
    url = f"sqlite:///{tmp_path / 'leases.db'}"
    migrate_database(url)
    first = Database(url)
    second = Database(url)

    assert first.acquire_job_lease("fixtures", "owner-a", ttl_seconds=60, now_epoch=100)
    assert not second.acquire_job_lease("fixtures", "owner-b", ttl_seconds=60, now_epoch=120)
    assert second.acquire_job_lease("fixtures", "owner-b", ttl_seconds=60, now_epoch=161)
    assert not first.release_job_lease("fixtures", "owner-a")
    assert second.release_job_lease("fixtures", "owner-b")


def test_scheduler_entrypoint_fails_closed_without_explicit_enable(monkeypatch) -> None:
    monkeypatch.delenv("ENABLE_SCHEDULER", raising=False)
    monkeypatch.setattr(scheduler_module, "build_scheduler", lambda: pytest.fail("must not build"))

    with pytest.raises(RuntimeError, match="disabled"):
        scheduler_module.main()


def test_result_persistence_and_reconciliation_are_atomic(tmp_path, monkeypatch) -> None:
    url = f"sqlite:///{tmp_path / 'atomic-results.db'}"
    migrate_database(url)
    database = Database(url)
    database.log_prediction(
        {
            "match_id": 1,
            "source": "fixture",
            "match_date": "2026-08-15T15:00:00+00:00",
            "model_name": "model",
            "model_version": "1",
            "run_kind": "live",
            "run_id": "run",
            "artifact_id": "artifact",
            "feature_data_cutoff": "2026-08-01T00:00:00+00:00",
            "pred_home_win": 0.6,
            "pred_draw": 0.2,
            "pred_away_win": 0.2,
            "created_at": "2026-08-02T00:00:00+00:00",
        }
    )

    def fail_reconcile(*_args):
        raise RuntimeError("boom")

    monkeypatch.setattr(database, "_reconcile_result_connection", fail_reconcile)
    with pytest.raises(RuntimeError, match="boom"):
        database.persist_results_and_reconcile(
            [
                {
                    "match_id": 1,
                    "source": "fixture",
                    "winner": "HOME_TEAM",
                    "status": "FINISHED",
                }
            ]
        )

    with database.engine.connect() as connection:
        assert connection.execute(text("SELECT COUNT(*) FROM matches")).scalar_one() == 0
        assert (
            connection.execute(
                text("SELECT actual_winner FROM predictions_log")
            ).scalar_one_or_none()
            is None
        )


def test_scheduler_honours_an_explicitly_empty_configuration() -> None:
    scheduler = build_scheduler(jobs={}, schedule={})

    assert scheduler.get_jobs() == []


def test_scheduler_resolves_schedule_when_it_is_built(monkeypatch) -> None:
    result = JobResult("fixtures", 0, 0, 0, 0)
    monkeypatch.setattr(settings, "SCHEDULE", {"fixtures": "15 3 * * *"})

    scheduler = build_scheduler(jobs={"fixtures": lambda: result})

    assert [job.id for job in scheduler.get_jobs()] == ["fixtures"]


def test_scheduler_error_listener_exposes_job_failures(caplog) -> None:
    event = SimpleNamespace(job_id="fixtures", exception=RuntimeError("upstream unavailable"))

    with caplog.at_level(logging.ERROR, logger="scheduler"):
        on_job_error(event)

    assert "Job 'fixtures' failed: upstream unavailable" in caplog.text


def test_run_job_rejects_unknown_names_and_returns_result() -> None:
    result = JobResult("fixtures", 0, 0, 0, 0)

    assert run_job("fixtures", jobs={"fixtures": lambda: result}) is result
    with pytest.raises(ValueError, match="Unknown job"):
        run_job("missing", jobs={"fixtures": lambda: result})
