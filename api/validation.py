"""Shared FastAPI/Pydantic request constraints and prediction-mode vocabulary."""

from __future__ import annotations

import re
from datetime import date
from typing import Annotated, Literal

from fastapi import Query
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator

from config.settings import (
    DEFAULT_API_PAGE_SIZE,
    LEAGUES,
    MAX_API_OFFSET,
    MAX_API_PAGE_SIZE,
    MAX_DATE_RANGE_DAYS,
    MAX_PREDICTION_BATCH_SIZE,
)

LEAGUE_KEY_MAX_LENGTH = 50
MODEL_NAME_MAX_LENGTH = 80
MODEL_VERSION_MAX_LENGTH = 20
ARTIFACT_ID_MAX_LENGTH = 100
LEAGUE_KEY_PATTERN = r"^[a-z0-9_]+$"
MODEL_NAME_PATTERN = r"^[A-Za-z0-9_.-]+$"


def _validate_league_key(value: str) -> str:
    if value not in LEAGUES:
        raise ValueError("unsupported league_key")
    return value


# Backtests are historical evaluations, not upcoming predictions. Legacy is a
# storage/migration value and is intentionally not exposed by evaluation APIs.
PublicPredictionRunKind = Literal["live", "demo"]
EvaluationRunKind = Literal["live", "backtest", "demo"]
PersistedRunKind = Literal["live", "backtest", "demo", "legacy"]

LeagueKey = Annotated[
    str,
    Query(
        min_length=1,
        max_length=LEAGUE_KEY_MAX_LENGTH,
        pattern=LEAGUE_KEY_PATTERN,
    ),
    AfterValidator(_validate_league_key),
]
ModelName = Annotated[
    str,
    Query(
        min_length=1,
        max_length=MODEL_NAME_MAX_LENGTH,
        pattern=MODEL_NAME_PATTERN,
    ),
]
ModelVersion = Annotated[
    str,
    Query(
        min_length=1,
        max_length=MODEL_VERSION_MAX_LENGTH,
        pattern=MODEL_NAME_PATTERN,
    ),
]
ArtifactId = Annotated[
    str,
    Query(
        min_length=1,
        max_length=ARTIFACT_ID_MAX_LENGTH,
        pattern=MODEL_NAME_PATTERN,
    ),
]
ApiPageSize = Annotated[int, Query(ge=1, le=MAX_API_PAGE_SIZE)]
ApiOffset = Annotated[int, Query(ge=0, le=MAX_API_OFFSET)]


class GenerationParameters(BaseModel):
    """Authenticated synchronous generation options; generation is always live."""

    model_config = ConfigDict(extra="forbid")

    preview: bool = False
    max_matches: int = Field(
        default=MAX_PREDICTION_BATCH_SIZE,
        ge=1,
        le=MAX_PREDICTION_BATCH_SIZE,
    )

    @field_validator("preview", mode="before")
    @classmethod
    def validate_preview(cls, value: object) -> object:
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.lower() in {"true", "false", "1", "0"}:
            return value.lower() in {"true", "1"}
        raise ValueError("preview must be true, false, 1, or 0")

    @field_validator("max_matches", mode="before")
    @classmethod
    def validate_max_matches_integer(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("max_matches must be an integer")
        if isinstance(value, str):
            value = value.strip()
            if not re.fullmatch(r"[+-]?\d+", value):
                raise ValueError("max_matches must be an integer")
        return value


class UpcomingPredictionParameters(BaseModel):
    """Validated filters for the bounded upcoming-prediction query."""

    model_config = ConfigDict(extra="forbid")

    league_key: LeagueKey | None = None
    run_kind: PublicPredictionRunKind = "live"
    limit: int = Field(default=DEFAULT_API_PAGE_SIZE, ge=1, le=MAX_API_PAGE_SIZE)


class MetricsParameters(BaseModel):
    """Validated identity and provenance filters for evaluation metrics."""

    model_config = ConfigDict(extra="forbid")

    model_name: ModelName = "temporal-stacked-xgboost"
    model_version: ModelVersion
    artifact_id: ArtifactId
    run_kind: EvaluationRunKind = "live"


class BoundedDateRange(BaseModel):
    """Inclusive date range with a fixed one-year operational ceiling."""

    model_config = ConfigDict(extra="forbid")

    start_date: date
    end_date: date

    @model_validator(mode="after")
    def validate_range(self) -> BoundedDateRange:
        if self.start_date > self.end_date:
            raise ValueError("start_date must be on or before end_date")
        inclusive_days = (self.end_date - self.start_date).days + 1
        if inclusive_days > MAX_DATE_RANGE_DAYS:
            raise ValueError(f"date range must not exceed {MAX_DATE_RANGE_DAYS} inclusive days")
        return self


__all__ = [
    "ArtifactId",
    "ApiOffset",
    "ApiPageSize",
    "BoundedDateRange",
    "EvaluationRunKind",
    "GenerationParameters",
    "LeagueKey",
    "MetricsParameters",
    "ModelName",
    "ModelVersion",
    "PersistedRunKind",
    "PublicPredictionRunKind",
    "UpcomingPredictionParameters",
]
