"""Trip duration at pickup, over HTTP.

uvicorn service.app:app --port 8080
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated
from zoneinfo import ZoneInfo

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from service.bundle import load, to_frame

log = logging.getLogger("uvicorn.error")
NEW_YORK = ZoneInfo("America/New_York")
Zone = Annotated[int, Field(ge=1, le=265, description="TLC taxi zone id")]


class Trip(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelt field is an error, not a silent None

    pickup_zone: Zone
    dropoff_zone: Zone
    pickup_at: datetime = Field(description="New York local time, or any time with a UTC offset")
    vendor_id: Annotated[int, Field(ge=1, le=7)] = 2
    passenger_count: Annotated[int, Field(ge=0, le=9)] | None = None

    @field_validator("pickup_at")
    @classmethod
    def new_york_time(cls, v: datetime) -> datetime:
        return v.astimezone(NEW_YORK).replace(tzinfo=None) if v.tzinfo else v


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    trips: Annotated[list[Trip], Field(min_length=1, max_length=1000)]


class Prediction(BaseModel):
    duration_min: float
    route_seen: bool = Field(
        description="False: too few training trips on this route, so a fallback was used"
    )


class PredictResponse(Prediction):
    model_version: str


class BatchResponse(BaseModel):
    model_version: str
    predictions: list[Prediction]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load once, before the first request. A bad bundle stops the process here."""
    folder = Path(os.getenv("MODEL_DIR", "artifacts/part10/bundle"))
    approved = os.getenv("MODEL_SHA256")
    if not approved:
        log.warning("MODEL_SHA256 is not set: the model file is checked only against its own metadata")
    b = load(folder, approved)
    b.model.set_params(model__n_jobs=1)  # one thread per request; scale with processes
    app.state.bundle, app.state.routes = b, b.routes()
    log.info("serving %s %s", b.meta["name"], b.meta["version"])
    yield
    app.state.bundle = None


app = FastAPI(title="Taxi trip duration", version="1.0.0", lifespan=lifespan)


@app.exception_handler(Exception)
async def unexpected(request: Request, exc: Exception) -> JSONResponse:
    log.error("unhandled error on %s", request.url.path, exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": "internal error"})


def score(trips: list[Trip]) -> list[Prediction]:
    b = app.state.bundle
    minutes = b.model.predict(to_frame([t.model_dump() for t in trips], b.boroughs))
    return [
        Prediction(
            duration_min=round(float(m), 2), route_seen=(t.pickup_zone, t.dropoff_zone) in app.state.routes
        )
        for m, t in zip(minutes, trips, strict=True)
    ]


@app.get("/health")
def health() -> dict:
    """Is the process alive? Must not depend on anything else."""
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict:
    """Should this copy receive traffic?"""
    b = getattr(app.state, "bundle", None)
    if b is None:
        raise HTTPException(503, "model not loaded")
    return {"status": "ready", "model": b.meta["name"], "model_version": b.meta["version"]}


@app.post("/predict")
def predict(trip: Trip) -> PredictResponse:
    return PredictResponse(**score([trip])[0].model_dump(), model_version=app.state.bundle.meta["version"])


@app.post("/predict/batch")
def predict_batch(batch: Batch) -> BatchResponse:
    return BatchResponse(model_version=app.state.bundle.meta["version"], predictions=score(batch.trips))
