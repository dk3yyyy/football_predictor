from __future__ import annotations

from datetime import date, timedelta

import pytest
from pydantic import TypeAdapter, ValidationError

from api.validation import (
    BoundedDateRange,
    EvaluationRunKind,
    GenerationParameters,
    PersistedRunKind,
    PublicPredictionRunKind,
)
from config.settings import (
    DEFAULT_API_PAGE_SIZE,
    MAX_API_OFFSET,
    MAX_API_PAGE_SIZE,
    MAX_BACKFILL_SEASONS,
    MAX_DATE_RANGE_DAYS,
    MAX_PREDICTION_BATCH_SIZE,
    parse_seasons,
)


def test_shared_resource_limits_preserve_public_defaults() -> None:
    assert DEFAULT_API_PAGE_SIZE == 50
    assert MAX_API_PAGE_SIZE == 100
    assert MAX_API_OFFSET == 10_000
    assert MAX_DATE_RANGE_DAYS == 366
    assert MAX_PREDICTION_BATCH_SIZE == 100
    assert MAX_BACKFILL_SEASONS == 10


def test_generation_parameters_accept_defaults_and_hard_boundaries() -> None:
    assert GenerationParameters().model_dump() == {
        "preview": False,
        "max_matches": MAX_PREDICTION_BATCH_SIZE,
    }
    assert GenerationParameters(preview=True, max_matches=1).max_matches == 1
    assert (
        GenerationParameters(max_matches=MAX_PREDICTION_BATCH_SIZE).max_matches
        == MAX_PREDICTION_BATCH_SIZE
    )


@pytest.mark.parametrize(
    "values",
    [
        {"max_matches": 0},
        {"max_matches": MAX_PREDICTION_BATCH_SIZE + 1},
        {"run_kind": "backtest"},
    ],
)
def test_generation_parameters_reject_oversized_or_mode_conflicting_values(
    values: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        GenerationParameters.model_validate(values)


def test_date_range_accepts_exact_hard_limit() -> None:
    start = date(2024, 1, 1)
    end = start + timedelta(days=MAX_DATE_RANGE_DAYS - 1)

    value = BoundedDateRange(start_date=start, end_date=end)

    assert value.start_date == start
    assert value.end_date == end


@pytest.mark.parametrize(
    ("start", "end", "message"),
    [
        (date(2026, 2, 2), date(2026, 2, 1), "on or before"),
        (
            date(2024, 1, 1),
            date(2024, 1, 1) + timedelta(days=MAX_DATE_RANGE_DAYS),
            "366",
        ),
    ],
)
def test_date_range_rejects_reversed_or_oversized_spans(
    start: date, end: date, message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        BoundedDateRange(start_date=start, end_date=end)


def test_date_range_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="extra"):
        BoundedDateRange.model_validate(
            {"start_date": "2026-01-01", "end_date": "2026-01-02", "mode": "live"}
        )


def test_run_kind_types_encode_live_backtest_visibility() -> None:
    public_adapter: TypeAdapter[PublicPredictionRunKind] = TypeAdapter(PublicPredictionRunKind)
    evaluation_adapter: TypeAdapter[EvaluationRunKind] = TypeAdapter(EvaluationRunKind)
    persisted_adapter: TypeAdapter[PersistedRunKind] = TypeAdapter(PersistedRunKind)

    assert {public_adapter.validate_python(value) for value in ("live", "demo")} == {
        "live",
        "demo",
    }
    with pytest.raises(ValidationError):
        public_adapter.validate_python("backtest")

    assert evaluation_adapter.validate_python("backtest") == "backtest"
    with pytest.raises(ValidationError):
        evaluation_adapter.validate_python("legacy")

    assert persisted_adapter.validate_python("legacy") == "legacy"


def test_backfill_season_list_is_bounded() -> None:
    accepted = ",".join(str(2000 + index) for index in range(MAX_BACKFILL_SEASONS))
    rejected = f"{accepted},2010"

    assert len(parse_seasons(accepted, current_season=2026)) == MAX_BACKFILL_SEASONS
    with pytest.raises(ValueError, match="at most 10"):
        parse_seasons(rejected, current_season=2026)
