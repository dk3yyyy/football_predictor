from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import TypeAdapter, ValidationError

from api.main import create_app
from api.validation import ApiOffset, ApiPageSize, BoundedDateRange
from config.settings import (
    LEAGUES,
    MAX_API_OFFSET,
    MAX_API_PAGE_SIZE,
    MAX_DATE_RANGE_DAYS,
    MAX_PREDICTION_BATCH_SIZE,
)
from db.database import Database
from db.migrations import migrate_database


def _database(tmp_path: Path) -> Database:
    url = f"sqlite:///{tmp_path / 'validation-regressions.db'}"
    migrate_database(url)
    return Database(url)


def _generation_client(tmp_path: Path, calls: list[dict[str, object]]) -> TestClient:
    def generator(**kwargs) -> list[dict]:
        calls.append(kwargs)
        return []

    return TestClient(
        create_app(
            database=_database(tmp_path),
            prediction_generator=generator,
            mutation_enabled=True,
            mutation_api_key="test-mutation-key-0000000000000001",  # pragma: allowlist secret - test-only value
            cors_origins=[],
        )
    )


def _assert_query_error(response, field: str) -> None:
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["query", field]


@pytest.mark.parametrize("value", [1, MAX_PREDICTION_BATCH_SIZE])
def test_generation_accepts_exact_batch_boundaries_and_forwards_them(
    tmp_path: Path, value: int
) -> None:
    calls: list[dict[str, object]] = []
    client = _generation_client(tmp_path, calls)

    response = client.post(
        "/predictions/generate",
        params={"max_matches": value},
        headers={"Authorization": "Bearer test-mutation-key-0000000000000001"},
    )

    assert response.status_code == 200
    assert calls == [{"persist": True, "max_matches": value}]


@pytest.mark.parametrize(
    ("query", "field"),
    [
        ({"max_matches": "0"}, "max_matches"),
        ({"max_matches": str(MAX_PREDICTION_BATCH_SIZE + 1)}, "max_matches"),
        ({"max_matches": "1.5"}, "max_matches"),
        ({"max_matches": "true"}, "max_matches"),
        ({"preview": "yes"}, "preview"),
        ({"run_kind": "backtest"}, "run_kind"),
        ({"unexpected": "value"}, "unexpected"),
    ],
)
def test_generation_rejects_invalid_or_contradictory_inputs_before_work(
    tmp_path: Path, query: dict[str, str], field: str
) -> None:
    calls: list[dict[str, object]] = []
    client = _generation_client(tmp_path, calls)

    response = client.post(
        "/predictions/generate",
        params=query,
        headers={"Authorization": "Bearer test-mutation-key-0000000000000001"},
    )

    _assert_query_error(response, field)
    assert calls == []


@pytest.mark.parametrize(
    ("preview", "persist"),
    [("true", False), ("1", False), ("false", True), ("0", True)],
)
def test_generation_preserves_legacy_boolean_query_forms(
    tmp_path: Path, preview: str, persist: bool
) -> None:
    calls: list[dict[str, object]] = []
    client = _generation_client(tmp_path, calls)

    response = client.post(
        "/predictions/generate",
        params={"preview": preview, "max_matches": "1"},
        headers={"Authorization": "Bearer test-mutation-key-0000000000000001"},
    )

    assert response.status_code == 200
    assert calls == [{"persist": persist, "max_matches": 1}]


@pytest.mark.parametrize(
    ("query", "field"),
    [
        ({"league_key": ""}, "league_key"),
        ({"league_key": "bad league!"}, "league_key"),
        ({"league_key": "a" * 51}, "league_key"),
        ({"league_key": "unknown_league"}, "league_key"),
        ({"limit": "0"}, "limit"),
        ({"limit": str(MAX_API_PAGE_SIZE + 1)}, "limit"),
        ({"limit": "1.5"}, "limit"),
        ({"run_kind": "backtest"}, "run_kind"),
        ({"offset": "0"}, "offset"),
    ],
)
def test_upcoming_rejects_malformed_identifiers_and_queries_before_database_work(
    tmp_path: Path, monkeypatch, query: dict[str, str], field: str
) -> None:
    database = _database(tmp_path)
    connection_calls: list[bool] = []

    def fail_if_connected():
        connection_calls.append(True)
        raise AssertionError("validation must happen before database access")

    monkeypatch.setattr(database.engine, "connect", fail_if_connected)
    client = TestClient(create_app(database=database, cors_origins=[]))

    response = client.get("/predictions/upcoming", params=query)

    _assert_query_error(response, field)
    assert connection_calls == []


@pytest.mark.parametrize("limit", [1, MAX_API_PAGE_SIZE])
def test_upcoming_accepts_exact_limit_boundaries_and_supported_league(
    tmp_path: Path, limit: int
) -> None:
    client = TestClient(create_app(database=_database(tmp_path), cors_origins=[]))

    response = client.get(
        "/predictions/upcoming",
        params={"league_key": next(iter(LEAGUES)), "run_kind": "live", "limit": limit},
    )

    assert response.status_code == 200
    assert response.json() == {"predictions": []}


@pytest.mark.parametrize(
    ("query", "field"),
    [
        ({"model_name": "", "model_version": "1", "artifact_id": "a"}, "model_name"),
        ({"model_name": "bad model!", "model_version": "1", "artifact_id": "a"}, "model_name"),
        ({"model_name": "a" * 81, "model_version": "1", "artifact_id": "a"}, "model_name"),
        ({"model_version": "", "artifact_id": "a"}, "model_version"),
        ({"model_version": "bad version!", "artifact_id": "a"}, "model_version"),
        ({"model_version": "a" * 21, "artifact_id": "a"}, "model_version"),
        ({"model_version": "1", "artifact_id": "a", "run_kind": "legacy"}, "run_kind"),
        ({"model_version": "1", "artifact_id": "a", "limit": "10"}, "limit"),
    ],
)
def test_metrics_rejects_invalid_queries_before_database_work(
    tmp_path: Path, monkeypatch, query: dict[str, str], field: str
) -> None:
    database = _database(tmp_path)
    calls: list[tuple[str, str, str, str]] = []

    def accuracy(
        model_name: str,
        model_version: str,
        artifact_id: str,
        run_kind: str = "live",
    ) -> dict:
        calls.append((model_name, model_version, artifact_id, run_kind))
        return {}

    monkeypatch.setattr(database, "get_prediction_accuracy", accuracy)
    client = TestClient(create_app(database=database, cors_origins=[]))

    response = client.get("/metrics", params=query)

    _assert_query_error(response, field)
    assert calls == []


@pytest.mark.parametrize("run_kind", ["live", "backtest", "demo"])
def test_metrics_forwards_normalized_supported_mode(
    tmp_path: Path, monkeypatch, run_kind: str
) -> None:
    database = _database(tmp_path)
    calls: list[tuple[str, str, str, str]] = []

    def accuracy(
        model_name: str,
        model_version: str,
        artifact_id: str,
        run_kind: str = "live",
    ) -> dict:
        calls.append((model_name, model_version, artifact_id, run_kind))
        return {}

    monkeypatch.setattr(database, "get_prediction_accuracy", accuracy)
    client = TestClient(create_app(database=database, cors_origins=[]))

    response = client.get(
        "/metrics",
        params={
            "model_name": "compatible-model.1",
            "model_version": "2026.07",
            "artifact_id": "artifact-2026.07",
            "run_kind": run_kind,
        },
    )

    assert response.status_code == 200
    assert response.json()["run_kind"] == run_kind
    assert response.json()["model_version"] == "2026.07"
    expected_calls = (
        []
        if run_kind == "demo"
        else [("compatible-model.1", "2026.07", "artifact-2026.07", run_kind)]
    )
    assert calls == expected_calls


def test_page_and_offset_types_accept_exact_bounds_and_reject_values_just_outside() -> None:
    page_size = TypeAdapter(ApiPageSize)
    offset = TypeAdapter(ApiOffset)

    assert page_size.validate_python(1) == 1
    assert page_size.validate_python(MAX_API_PAGE_SIZE) == MAX_API_PAGE_SIZE
    assert offset.validate_python(0) == 0
    assert offset.validate_python(MAX_API_OFFSET) == MAX_API_OFFSET

    for adapter, value in (
        (page_size, 0),
        (page_size, MAX_API_PAGE_SIZE + 1),
        (offset, -1),
        (offset, MAX_API_OFFSET + 1),
    ):
        with pytest.raises(ValidationError):
            adapter.validate_python(value)


def test_date_range_parses_and_accepts_exact_inclusive_ceiling() -> None:
    start = date(2024, 1, 1)
    end = start + timedelta(days=MAX_DATE_RANGE_DAYS - 1)

    value = BoundedDateRange.model_validate(
        {"start_date": start.isoformat(), "end_date": end.isoformat()}
    )

    assert (value.start_date, value.end_date) == (start, end)


@pytest.mark.parametrize(
    ("start", "end", "message"),
    [
        ("not-a-date", "2026-01-01", "valid date"),
        ("2026-02-02", "2026-02-01", "on or before"),
        (
            "2024-01-01",
            (date(2024, 1, 1) + timedelta(days=MAX_DATE_RANGE_DAYS)).isoformat(),
            str(MAX_DATE_RANGE_DAYS),
        ),
    ],
)
def test_date_range_rejects_malformed_reversed_and_just_over_limit_spans(
    start: str, end: str, message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        BoundedDateRange.model_validate({"start_date": start, "end_date": end})
