from __future__ import annotations

import logging
import os
import secrets
import threading
from collections.abc import Callable
from datetime import datetime, timezone
from functools import partial
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, Header, HTTPException, Query, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from db.database import Database
from db.migrations import HEAD_REVISION
from models.predict import get_predictions

logger = logging.getLogger(__name__)


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    return default if value is None else value.strip().lower() in {"1", "true", "yes", "on"}


def _cors_origins_from_env() -> list[str]:
    origins = [item.strip() for item in os.getenv("CORS_ORIGINS", "").split(",") if item.strip()]
    if "*" in origins:
        raise ValueError(
            "CORS_ORIGINS must be an explicit allowlist; wildcard origins are forbidden"
        )
    return origins


def create_app(
    *,
    database: Database | None = None,
    prediction_generator: Callable[[], list[dict]] | None = None,
    mutation_enabled: bool | None = None,
    mutation_api_key: str | None = None,
    cors_origins: list[str] | None = None,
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

    allowed_origins = _cors_origins_from_env() if cors_origins is None else cors_origins
    if "*" in allowed_origins:
        raise ValueError("CORS origins must be explicit")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
    )

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid4())
        request.state.request_id = request_id
        response: Response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    @app.get("/health")
    def health_check() -> dict[str, str]:
        return {"status": "ok", "timestamp": datetime.now(timezone.utc).isoformat()}

    @app.get("/ready")
    def readiness_check() -> dict[str, str]:
        try:
            with app.state.database.engine.connect() as connection:
                connection.execute(text("SELECT 1"))
                revision = connection.execute(
                    text("SELECT version_num FROM alembic_version")
                ).scalar_one()
            if revision != HEAD_REVISION:
                raise RuntimeError("schema revision does not match application head")
        except (SQLAlchemyError, RuntimeError):
            logger.exception("Database readiness check failed")
            raise HTTPException(status_code=503, detail="Database is not ready.") from None
        return {"status": "ready"}

    @app.get("/predictions/upcoming")
    def upcoming_predictions(
        league_key: Annotated[
            str | None, Query(min_length=1, max_length=50, pattern=r"^[a-z0-9_]+$")
        ] = None,
        run_kind: Literal["live", "demo"] = "live",
        limit: Annotated[int, Query(ge=1, le=100)] = 50,
    ) -> dict[str, list[dict]]:
        query = """
            SELECT * FROM predictions_log
            WHERE actual_winner IS NULL
              AND match_date >= :today
              AND run_kind = :run_kind
        """
        params: dict[str, object] = {
            "today": datetime.now(timezone.utc).isoformat(),
            "run_kind": run_kind,
            "limit": limit,
        }
        if league_key:
            query += " AND league_key = :league"
            params["league"] = league_key
        query += " ORDER BY match_date ASC, match_id ASC LIMIT :limit"
        with app.state.database.engine.connect() as connection:
            rows = connection.execute(text(query), params).mappings().all()
        return {"predictions": [dict(row) for row in rows]}

    @app.post("/predictions/generate")
    def trigger_predictions(
        request: Request, authorization: Annotated[str | None, Header()] = None
    ) -> dict:
        if not app.state.mutation_enabled:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found.")
        expected_key = app.state.mutation_api_key
        if not expected_key:
            logger.error("Mutation endpoint enabled without MUTATION_API_KEY")
            raise HTTPException(status_code=503, detail="Mutation endpoint is unavailable.")
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Bearer authentication required.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        supplied_key = authorization.removeprefix("Bearer ")
        if not secrets.compare_digest(supplied_key, expected_key):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Forbidden.")
        if not app.state.generation_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="Prediction generation is already running.")
        try:
            predictions = app.state.prediction_generator()
            return {"status": "success", "generated_count": len(predictions)}
        except Exception:
            logger.exception("Prediction generation failed request_id=%s", request.state.request_id)
            raise HTTPException(status_code=500, detail="Prediction generation failed.") from None
        finally:
            app.state.generation_lock.release()

    @app.get("/metrics")
    def get_metrics(
        model_name: Annotated[
            str, Query(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9_.-]+$")
        ] = "temporal-stacked-xgboost",
        run_kind: Literal["live", "backtest", "demo"] = "live",
    ) -> dict:
        accuracy = app.state.database.get_prediction_accuracy(model_name, run_kind=run_kind)
        if not accuracy or not accuracy.get("total"):
            return {
                "model_name": model_name,
                "run_kind": run_kind,
                "message": "No evaluated predictions yet.",
            }
        return {
            "model_name": model_name,
            "run_kind": run_kind,
            "total_evaluations": accuracy["total"],
            "correct_predictions": accuracy["correct"],
            "accuracy_pct": accuracy["accuracy_pct"],
        }

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
