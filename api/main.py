from __future__ import annotations

import logging
import os
import re
import secrets
import threading
import traceback
from collections.abc import Callable
from datetime import datetime, timezone
from functools import partial
from inspect import signature
from typing import Annotated
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from api.validation import GenerationParameters, MetricsParameters, UpcomingPredictionParameters
from db.database import LIVE_PREDICTION_CHRONOLOGY_SQL, Database
from db.demo_data import demo_notice
from db.migrations import HEAD_REVISION, validate_schema_connection
from models.predict import get_predictions

MIN_MUTATION_API_KEY_LENGTH = 32

logger = logging.getLogger(__name__)

_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")
_MUTATION_BEARER = HTTPBearer(auto_error=False, scheme_name="MutationBearer")
_UPCOMING_PUBLIC_COLUMNS = (
    "source",
    "match_id",
    "home_team",
    "away_team",
    "match_date",
    "league_key",
    "model_name",
    "model_version",
    "run_kind",
    "feature_data_cutoff",
    "pred_home_win",
    "pred_draw",
    "pred_away_win",
    "pred_home_goals",
    "pred_away_goals",
    "confidence",
    "created_at",
)


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    return default if value is None else value.strip().lower() in {"1", "true", "yes", "on"}


def _normalize_cors_origins(origins: list[str]) -> list[str]:
    normalized = list(dict.fromkeys(item.strip() for item in origins if item.strip()))
    if "*" in normalized:
        raise ValueError(
            "CORS_ORIGINS must be an explicit allowlist; wildcard origins are forbidden"
        )
    return normalized


def _cors_origins_from_env() -> list[str]:
    return _normalize_cors_origins(os.getenv("CORS_ORIGINS", "").split(","))


def _request_id_from_header(value: str | None) -> str:
    if value and _REQUEST_ID_PATTERN.fullmatch(value):
        return value
    return str(uuid4())


def _log_exception_safely(
    event: str,
    exc: Exception,
    *,
    request_id: str,
    request: Request,
) -> None:
    frames = tuple(
        f"{frame.filename}:{frame.lineno}:{frame.name}"
        for frame in traceback.extract_tb(exc.__traceback__)
    )
    logger.error(
        "%s request_id=%s exception_type=%s",
        event,
        request_id,
        type(exc).__name__,
        extra={
            "request_id": request_id,
            "request_method": request.method,
            "request_path": request.url.path,
            "exception_type": type(exc).__name__,
            "exception_frames": frames,
        },
    )


def create_app(
    *,
    database: Database | None = None,
    prediction_generator: Callable[..., list[dict]] | None = None,
    mutation_enabled: bool | None = None,
    mutation_api_key: str | None = None,
    cors_origins: list[str] | None = None,
    generation_lease_ttl_seconds: int = 1800,
    generation_heartbeat_interval_seconds: float | None = None,
) -> FastAPI:
    """Build an application with explicit, preview-safe dependencies and policy."""
    app = FastAPI(
        title="Football Predictor API",
        description="Programmatic access to ML match outcome and expected-goal estimates.",
        version="2.0.0",
    )
    app.state.database = database or Database()
    app.state.prediction_generator = prediction_generator or partial(
        get_predictions, database=app.state.database
    )
    app.state.mutation_enabled = (
        _env_flag("ENABLE_MUTATION_ENDPOINTS") if mutation_enabled is None else mutation_enabled
    )
    app.state.mutation_api_key = (
        os.getenv("MUTATION_API_KEY") if mutation_api_key is None else mutation_api_key
    )
    app.state.generation_lock = threading.Lock()
    app.state.generation_lease_owner = f"api-{uuid4()}"
    if generation_lease_ttl_seconds < 1:
        raise ValueError("generation lease TTL must be positive")
    app.state.generation_lease_ttl_seconds = generation_lease_ttl_seconds
    app.state.generation_heartbeat_interval_seconds = (
        max(0.1, generation_lease_ttl_seconds / 3)
        if generation_heartbeat_interval_seconds is None
        else generation_heartbeat_interval_seconds
    )

    allowed_origins = _normalize_cors_origins(
        _cors_origins_from_env() if cors_origins is None else cors_origins
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
    )

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        request_id = _request_id_from_header(request.headers.get("X-Request-ID"))
        request.state.request_id = request_id
        response: Response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    @app.exception_handler(Exception)
    async def unexpected_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", str(uuid4()))
        _log_exception_safely(
            "Unhandled API exception",
            exc,
            request_id=request_id,
            request=request,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error."},
            headers={"X-Request-ID": request_id},
        )

    @app.get("/health")
    def health_check() -> dict[str, str]:
        return {"status": "ok", "timestamp": datetime.now(timezone.utc).isoformat()}

    @app.get("/ready")
    def readiness_check(request: Request) -> dict[str, str]:
        try:
            with app.state.database.engine.connect() as connection:
                connection.execute(text("SELECT 1"))
                revision = connection.execute(
                    text("SELECT version_num FROM alembic_version")
                ).scalar_one()
                validate_schema_connection(connection)
            if revision != HEAD_REVISION:
                raise RuntimeError("schema revision does not match application head")
        except (SQLAlchemyError, RuntimeError) as exc:
            _log_exception_safely(
                "Database readiness check failed",
                exc,
                request_id=request.state.request_id,
                request=request,
            )
            raise HTTPException(status_code=503, detail="Database is not ready.") from None
        return {"status": "ready"}

    @app.get("/predictions/upcoming")
    def upcoming_predictions(
        parameters: Annotated[UpcomingPredictionParameters, Query()],
    ) -> dict[str, object]:
        query = f"""
            SELECT {", ".join(_UPCOMING_PUBLIC_COLUMNS)} FROM predictions_log
            WHERE actual_winner IS NULL
              AND match_date >= :today
              AND run_kind = :run_kind
              AND {LIVE_PREDICTION_CHRONOLOGY_SQL}
        """
        params: dict[str, object] = {
            "today": datetime.now(timezone.utc).isoformat(),
            "run_kind": parameters.run_kind,
            "limit": parameters.limit,
        }
        if parameters.league_key:
            query += " AND league_key = :league"
            params["league"] = parameters.league_key
        query += " ORDER BY match_date ASC, match_id ASC LIMIT :limit"
        with app.state.database.engine.connect() as connection:
            rows = connection.execute(text(query), params).mappings().all()
        payload: dict[str, object] = {"predictions": [dict(row) for row in rows]}
        if parameters.run_kind == "demo":
            payload.update(demo_notice())
        return payload

    def require_generation_access(
        request: Request,
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_MUTATION_BEARER)],
    ) -> None:
        if not app.state.mutation_enabled:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found.")
        expected_key = app.state.mutation_api_key
        if not expected_key or len(expected_key) < MIN_MUTATION_API_KEY_LENGTH:
            logger.error("Mutation endpoint enabled without a sufficiently strong MUTATION_API_KEY")
            raise HTTPException(status_code=503, detail="Mutation endpoint is unavailable.")
        if credentials is None or credentials.scheme.lower() != "bearer":
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Bearer authentication required.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        supplied_key = credentials.credentials
        if not supplied_key.strip():
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Bearer authentication required.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        if not secrets.compare_digest(supplied_key, expected_key):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Forbidden.")

    @app.post("/predictions/generate", dependencies=[Depends(require_generation_access)])
    def trigger_predictions(
        request: Request,
        parameters: Annotated[GenerationParameters, Query()],
    ) -> dict:
        content_length = request.headers.get("content-length", "0")
        if content_length != "0" or request.headers.get("transfer-encoding"):
            raise HTTPException(status_code=422, detail="Request body is not supported.")

        if not app.state.generation_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="Prediction generation is already running.")
        lease_acquired = False
        owner_id = f"{app.state.generation_lease_owner}:{uuid4()}"
        stop_heartbeat = threading.Event()
        lease_lost = threading.Event()
        heartbeat_thread: threading.Thread | None = None
        try:
            lease_acquired = app.state.database.acquire_job_lease(
                "prediction-generation",
                owner_id,
                ttl_seconds=app.state.generation_lease_ttl_seconds,
            )
            if not lease_acquired:
                raise HTTPException(
                    status_code=409, detail="Prediction generation is already running."
                )

            def heartbeat() -> None:
                while not stop_heartbeat.wait(app.state.generation_heartbeat_interval_seconds):
                    try:
                        renewed = app.state.database.renew_job_lease(
                            "prediction-generation",
                            owner_id,
                            ttl_seconds=app.state.generation_lease_ttl_seconds,
                        )
                    except Exception:
                        logger.exception("Prediction-generation lease renewal failed")
                        renewed = False
                    if not renewed:
                        lease_lost.set()
                        return

            def lease_guard() -> None:
                if lease_lost.is_set() or not app.state.database.owns_job_lease(
                    "prediction-generation", owner_id
                ):
                    lease_lost.set()
                    raise RuntimeError("prediction-generation lease ownership lost")

            heartbeat_thread = threading.Thread(
                target=heartbeat,
                name="lease-heartbeat-prediction-generation",
                daemon=True,
            )
            heartbeat_thread.start()
            generator_parameters = signature(app.state.prediction_generator).parameters
            supports_guard = "lease_guard" in generator_parameters
            generator_kwargs: dict[str, object] = {
                "persist": not parameters.preview,
                "max_matches": parameters.max_matches,
            }
            if supports_guard:
                generator_kwargs["lease_guard"] = lease_guard
            if "lease_fence" in generator_parameters:
                generator_kwargs["lease_fence"] = ("prediction-generation", owner_id)
            predictions = app.state.prediction_generator(**generator_kwargs)
            lease_guard()
            return {
                "status": "preview" if parameters.preview else "success",
                "generated_count": len(predictions),
            }
        except HTTPException:
            raise
        except Exception as exc:
            _log_exception_safely(
                "Prediction generation failed",
                exc,
                request_id=request.state.request_id,
                request=request,
            )
            raise HTTPException(status_code=500, detail="Prediction generation failed.") from None
        finally:
            stop_heartbeat.set()
            if heartbeat_thread is not None:
                heartbeat_thread.join(timeout=2)
            if lease_acquired:
                app.state.database.release_job_lease("prediction-generation", owner_id)
            app.state.generation_lock.release()

    @app.get("/metrics")
    def get_metrics(
        parameters: Annotated[MetricsParameters, Query()],
    ) -> dict:
        if parameters.run_kind == "demo":
            return {
                "model_name": parameters.model_name,
                "model_version": parameters.model_version,
                "artifact_id": parameters.artifact_id,
                "run_kind": parameters.run_kind,
                "message": "Synthetic demo rows are not performance evidence.",
                **demo_notice(),
            }
        accuracy = app.state.database.get_prediction_accuracy(
            parameters.model_name,
            parameters.model_version,
            parameters.artifact_id,
            run_kind=parameters.run_kind,
        )
        if not accuracy or not accuracy.get("total"):
            payload: dict[str, object] = {
                "model_name": parameters.model_name,
                "model_version": parameters.model_version,
                "artifact_id": parameters.artifact_id,
                "run_kind": parameters.run_kind,
                "message": "No evaluated predictions yet.",
            }
        else:
            payload = {
                "model_name": parameters.model_name,
                "model_version": parameters.model_version,
                "artifact_id": parameters.artifact_id,
                "run_kind": parameters.run_kind,
                "total_evaluations": accuracy["total"],
                "correct_predictions": accuracy["correct"],
                "accuracy_pct": accuracy["accuracy_pct"],
            }
        return payload

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
