"""Single-process APScheduler jobs with injected dependencies and observable failures."""

from __future__ import annotations

import logging
import os
import signal
import sys
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from inspect import signature
from typing import Any
from uuid import uuid4

from apscheduler.events import EVENT_JOB_ERROR, EVENT_JOB_EXECUTED
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from sqlalchemy import text

from config import settings
from db.database import Database, LeaseFence
from scrapers.fbref import FBrefScraper
from scrapers.football_data import FootballDataScraper
from scrapers.injuries import InjuryScraper
from scrapers.odds import ODDSPORTAL_LEAGUES, OddsScraper

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class JobResult:
    job_name: str
    attempted: int
    succeeded: int
    failed: int
    rows_written: int
    failures: tuple[str, ...] = ()


class JobExecutionError(RuntimeError):
    """A scheduler-visible partial or total job failure with structured context."""

    def __init__(self, result: JobResult):
        self.result = result
        super().__init__(
            f"{result.job_name} failed for {result.failed}/{result.attempted} units: "
            f"{', '.join(result.failures)}"
        )


def _raise_if_failed(result: JobResult) -> JobResult:
    if result.failed:
        raise JobExecutionError(result)
    return result


def _fenced_write(
    method: Callable[..., int], payload: object, lease_fence: LeaseFence | None
) -> int:
    if lease_fence is None:
        return method(payload)
    return method(payload, lease_fence=lease_fence)


def job_fixtures(
    database: Any | None = None,
    scraper: Any | None = None,
    *,
    leagues: Mapping[str, str | None] | None = None,
    lease_guard: Callable[[], None] | None = None,
    lease_fence: LeaseFence | None = None,
) -> JobResult:
    database = database or Database()
    scraper = scraper or FootballDataScraper()
    leagues = settings.LEAGUES if leagues is None else leagues
    attempted = succeeded = rows = 0
    failures: list[str] = []
    for league_key, external_code in leagues.items():
        if external_code is None:
            continue
        attempted += 1
        try:
            if lease_guard is not None:
                lease_guard()
            fixtures = scraper.scrape_fixtures(league_key, days_ahead=14)
            if lease_guard is not None:
                lease_guard()
            rows += _fenced_write(database.upsert_matches, fixtures, lease_fence)
            succeeded += 1
        except Exception:
            failures.append(league_key)
            logger.exception("Fixture scrape failed for league=%s", league_key)
    result = JobResult("fixtures", attempted, succeeded, len(failures), rows, tuple(failures))
    logger.info("JOB fixtures complete: %s", result)
    return _raise_if_failed(result)


def _backfill_match_details(
    database: Database,
    scraper: FootballDataScraper,
    lease_guard: Callable[[], None] | None = None,
    lease_fence: LeaseFence | None = None,
) -> tuple[int, tuple[str, ...]]:
    with database.engine.connect() as connection:
        rows = (
            connection.execute(
                text(
                    """
                SELECT m.match_id FROM matches m
                LEFT JOIN match_details md
                  ON m.source = md.source AND m.match_id = md.match_id
                WHERE m.status = 'FINISHED'
                  AND m.source = 'football-data.org'
                  AND md.match_id IS NULL
                ORDER BY m.utc_date DESC LIMIT 20
                """
                )
            )
            .scalars()
            .all()
        )
    stored = 0
    failures: list[str] = []
    for match_id in rows:
        try:
            if lease_guard is not None:
                lease_guard()
            detail = scraper.scrape_match_detail(match_id)
            detail["source"] = "football-data.org"
            if lease_guard is not None:
                lease_guard()
            _fenced_write(database.insert_match_details, detail, lease_fence)
            stored += 1
        except Exception:
            failures.append(str(match_id))
            logger.exception("Match-detail scrape failed for match_id=%s", match_id)
    return stored, tuple(failures)


def job_results(
    database: Any | None = None,
    scraper: Any | None = None,
    *,
    leagues: Mapping[str, str | None] | None = None,
    lease_guard: Callable[[], None] | None = None,
    lease_fence: LeaseFence | None = None,
) -> JobResult:
    database = database or Database()
    scraper = scraper or FootballDataScraper()
    leagues = settings.LEAGUES if leagues is None else leagues
    attempted = succeeded = written = 0
    failures: list[str] = []
    for league_key, external_code in leagues.items():
        if external_code is None:
            continue
        attempted += 1
        try:
            if lease_guard is not None:
                lease_guard()
            results = scraper.scrape_results(league_key, days_back=3)
            if lease_guard is not None:
                lease_guard()
            written += _fenced_write(database.persist_results_and_reconcile, results, lease_fence)
            succeeded += 1
        except Exception:
            failures.append(league_key)
            logger.exception("Result scrape failed for league=%s", league_key)
    detail_rows, detail_failures = _backfill_match_details(
        database, scraper, lease_guard, lease_fence
    )
    failures.extend(f"match:{match_id}" for match_id in detail_failures)
    result = JobResult(
        "results",
        attempted + len(detail_failures) + detail_rows,
        succeeded + detail_rows,
        len(failures),
        written + detail_rows,
        tuple(failures),
    )
    logger.info("JOB results complete: %s", result)
    return _raise_if_failed(result)


def job_squad_stats(
    database: Any | None = None,
    scraper: Any | None = None,
    *,
    leagues: Mapping[str, str | None] | None = None,
    season: int | None = None,
    lease_guard: Callable[[], None] | None = None,
    lease_fence: LeaseFence | None = None,
) -> JobResult:
    database = database or Database()
    scraper = scraper or FBrefScraper()
    leagues = settings.LEAGUES if leagues is None else leagues
    season = (
        settings.parse_current_season(os.getenv("FOOTBALL_CURRENT_SEASON"))
        if season is None
        else season
    )
    attempted = succeeded = rows_written = 0
    failures: list[str] = []
    for league_key, external_code in leagues.items():
        if external_code is None:
            continue
        attempted += 1
        try:
            if lease_guard is not None:
                lease_guard()
            stats = scraper.scrape_all_stats(league_key, season)
            if lease_guard is not None:
                lease_guard()
            rows_written += _fenced_write(database.insert_squad_stats, stats, lease_fence)
            succeeded += 1
        except Exception:
            failures.append(league_key)
            logger.exception(
                "Squad-stats scrape failed for league=%s season=%s", league_key, season
            )
    result = JobResult(
        "squad_stats", attempted, succeeded, len(failures), rows_written, tuple(failures)
    )
    logger.info("JOB squad_stats complete: %s", result)
    return _raise_if_failed(result)


def job_injuries(
    database: Database | None = None,
    scraper: InjuryScraper | None = None,
    *,
    lease_guard: Callable[[], None] | None = None,
    lease_fence: LeaseFence | None = None,
) -> JobResult:
    database = database or Database()
    scraper = scraper or InjuryScraper()
    try:
        if lease_guard is not None:
            lease_guard()
        injuries = scraper.scrape_all_teams()
        if lease_guard is not None:
            lease_guard()
        rows = _fenced_write(database.insert_injuries, injuries, lease_fence)
    except Exception:
        logger.exception("Injury scrape failed")
        raise JobExecutionError(JobResult("injuries", 1, 0, 1, 0, ("all-teams",))) from None
    return JobResult("injuries", 1, 1, 0, rows)


def job_odds(
    database: Database | None = None,
    scraper: OddsScraper | None = None,
    *,
    leagues: Iterable[str] = tuple(ODDSPORTAL_LEAGUES),
    lease_guard: Callable[[], None] | None = None,
    lease_fence: LeaseFence | None = None,
) -> JobResult:
    database = database or Database()
    scraper = scraper or OddsScraper()
    attempted = succeeded = rows = 0
    failures: list[str] = []
    for league_key in leagues:
        attempted += 1
        try:
            if lease_guard is not None:
                lease_guard()
            odds = scraper.scrape_league_odds(league_key)
            if lease_guard is not None:
                lease_guard()
            rows += _fenced_write(database.insert_odds, odds, lease_fence)
            succeeded += 1
        except Exception:
            failures.append(league_key)
            logger.exception("Odds scrape failed for league=%s", league_key)
    result = JobResult("odds", attempted, succeeded, len(failures), rows, tuple(failures))
    return _raise_if_failed(result)


JOBS: dict[str, Callable[[], JobResult]] = {
    "fixtures": job_fixtures,
    "results": job_results,
    "squad_stats": job_squad_stats,
    "injuries": job_injuries,
    "odds": job_odds,
}


def run_job(
    name: str,
    *,
    jobs: Mapping[str, Callable[[], JobResult]] | None = None,
    lease_database: Database | None = None,
    owner_id: str | None = None,
    lease_ttl_seconds: int = 7200,
) -> JobResult:
    registry = JOBS if jobs is None else jobs
    function = registry.get(name)
    if function is None:
        raise ValueError(f"Unknown job: {name}. Available: {list(registry)}")
    logger.info("Manual trigger: %s", name)
    return _run_with_lease(
        name,
        function,
        lease_database or Database(),
        owner_id or f"job-{uuid4()}",
        lease_ttl_seconds,
    )


def on_job_executed(event: Any) -> None:
    logger.info(
        "Job '%s' completed at %s result=%s",
        event.job_id,
        datetime.now(timezone.utc).isoformat(),
        event.retval,
    )


def on_job_error(event: Any) -> None:
    logger.error("Job '%s' failed: %s", event.job_id, event.exception)


def _run_with_lease(
    job_name: str,
    function: Callable[..., JobResult],
    database: Database,
    owner_id: str,
    lease_ttl_seconds: int,
    *,
    heartbeat_interval_seconds: float | None = None,
) -> JobResult:
    if not database.acquire_job_lease(job_name, owner_id, ttl_seconds=lease_ttl_seconds):
        raise JobExecutionError(JobResult(job_name, 0, 0, 1, 0, ("active-database-lease",)))
    stop_heartbeat = threading.Event()
    lease_lost = threading.Event()
    heartbeat_interval = (
        max(0.1, lease_ttl_seconds / 3)
        if heartbeat_interval_seconds is None
        else heartbeat_interval_seconds
    )

    def heartbeat() -> None:
        while not stop_heartbeat.wait(heartbeat_interval):
            try:
                renewed = database.renew_job_lease(
                    job_name, owner_id, ttl_seconds=lease_ttl_seconds
                )
            except Exception:
                logger.exception("Job lease renewal failed: job=%s", job_name)
                renewed = False
            if not renewed:
                lease_lost.set()
                return

    heartbeat_thread = threading.Thread(
        target=heartbeat,
        name=f"lease-heartbeat-{job_name}",
        daemon=True,
    )
    heartbeat_thread.start()

    def lease_guard() -> None:
        owns_lease = getattr(database, "owns_job_lease", None)
        if lease_lost.is_set() or (owns_lease is not None and not owns_lease(job_name, owner_id)):
            lease_lost.set()
            raise JobExecutionError(JobResult(job_name, 0, 0, 1, 0, ("lease-ownership-lost",)))

    try:
        parameters = signature(function).parameters
        function_kwargs: dict[str, object] = {}
        if "lease_guard" in parameters:
            function_kwargs["lease_guard"] = lease_guard
        if "lease_fence" in parameters:
            function_kwargs["lease_fence"] = (job_name, owner_id)
        result = function(**function_kwargs)
        lease_guard()
        return result
    finally:
        stop_heartbeat.set()
        heartbeat_thread.join(timeout=max(1.0, heartbeat_interval * 2))
        if not database.release_job_lease(job_name, owner_id):
            logger.warning("Job lease was no longer owned at release: job=%s", job_name)


def build_scheduler(
    *,
    jobs: Mapping[str, Callable[[], JobResult]] | None = None,
    schedule: Mapping[str, str] | None = None,
    misfire_grace_time: int = 3600,
    lease_database: Database | None = None,
    lease_ttl_seconds: int = 7200,
) -> BlockingScheduler:
    registry = JOBS if jobs is None else jobs
    configured_schedule = settings.SCHEDULE if schedule is None else schedule
    lease_database = lease_database or Database()
    scheduler = BlockingScheduler(timezone="UTC")
    scheduler.add_listener(on_job_executed, EVENT_JOB_EXECUTED)
    scheduler.add_listener(on_job_error, EVENT_JOB_ERROR)
    for job_name, cron_expression in configured_schedule.items():
        function = registry.get(job_name)
        if function is None:
            logger.warning("No function for scheduled job: %s", job_name)
            continue
        scheduler.add_job(
            run_job,
            trigger=CronTrigger.from_crontab(cron_expression, timezone="UTC"),
            args=(job_name,),
            kwargs={
                "jobs": registry,
                "lease_database": lease_database,
                "lease_ttl_seconds": lease_ttl_seconds,
            },
            id=job_name,
            name=job_name,
            misfire_grace_time=misfire_grace_time,
            coalesce=True,
            max_instances=1,
            replace_existing=True,
        )
    return scheduler


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )
    if os.getenv("ENABLE_SCHEDULER", "").strip().lower() not in {"1", "true", "yes"}:
        raise RuntimeError("Scheduler is disabled; set ENABLE_SCHEDULER=true to start it")
    logger.info("Starting football predictor scheduler with database-backed leases")
    if os.getenv("SCHEDULER_RUN_ON_STARTUP", "").strip().lower() in {"1", "true", "yes"}:
        run_job("fixtures")

    scheduler = build_scheduler()

    def handle_shutdown(signum: int, frame: object) -> None:
        logger.info("Shutdown signal %s received", signum)
        scheduler.shutdown(wait=False)
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_shutdown)
    signal.signal(signal.SIGTERM, handle_shutdown)
    scheduler.start()


if __name__ == "__main__":
    main()
