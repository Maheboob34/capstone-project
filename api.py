"""Prediction API for the Rail Cascade Monitor.

Run locally:   uvicorn api:app --reload        (docs at http://127.0.0.1:8000/docs)
In Docker:     docker build -t rail-cascade-api . && docker run -p 8000:8000 rail-cascade-api
Uses the files in ./model (created by train_final.py); set MODEL_DIR to use another folder.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from predictor import Predictor

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["predictor"] = Predictor.load(os.environ.get("MODEL_DIR"))
    yield
    STATE.clear()


app = FastAPI(
    title="Rail Cascade Monitor API",
    description="Probability that a new train delay spreads to other trains at the same station within 30 minutes.",
    version="1.0.0",
    lifespan=lifespan,
)


class DelayEvent(BaseModel):
    """A primary delay (10+ minutes that just appeared at a stop). Anything left out is filled with the training median."""

    eva: Optional[str] = Field(None, description="Station ID (EVA). Fills the station size and history features.")
    delay_min: float = Field(..., ge=0, le=600, description="Size of the delay in minutes")
    hour: int = Field(..., ge=0, le=23, description="Hour of the day (local time)")
    dow: int = Field(..., ge=0, le=6, description="Day of the week, Monday = 0")
    train_type: Optional[str] = Field(None, description="Train type, for example ICE, IC, RE or RB; unknown types count as 'other'")
    n_sched_next30: Optional[float] = Field(None, ge=0, description="Other trains planned at the station in the next 30 minutes")
    n_prev30: Optional[float] = Field(None, ge=0, description="Other train stops at the station in the last 30 minutes")
    n_late_prev30: Optional[float] = Field(None, ge=0, description="Of those, how many were 5+ minutes late")
    n_nbr_late_prev30: Optional[float] = Field(None, ge=0, description="Late stops at neighbouring stations in the last 30 minutes")
    net_late_share_30: Optional[float] = Field(None, ge=0, le=1, description="Share of all stops in the network that were late in the last 30 minutes")
    net_late_share_180: Optional[float] = Field(None, ge=0, le=1)
    net_primary_60: Optional[float] = Field(None, ge=0)
    net_primary_180: Optional[float] = Field(None, ge=0)


class Prediction(BaseModel):
    p_k2: float = Field(description="Calibrated probability that 2+ other trains are delayed")
    p_k4: float = Field(description="Calibrated probability that 4+ other trains are delayed (severe cascade)")
    p_k2_raw: float
    p_k4_raw: float
    band: str = Field(description="normal, elevated (top 30% of risk) or high (top 10%)")
    base_rate_k2: Optional[float] = Field(description="Share of all primary delays that became cascades in training")


def get_predictor() -> Predictor:
    if "predictor" not in STATE:
        raise HTTPException(503, "Model not loaded")
    return STATE["predictor"]


@app.get("/health")
def health() -> dict:
    p = get_predictor()
    return {"status": "ok", "trained": p.meta.get("trained"), "stations": len(p.stations)}


@app.get("/stations")
def stations(q: Optional[str] = None, limit: int = 50) -> list[dict]:
    """Station IDs and names, optionally filtered by part of the name."""
    df = get_predictor().stations[["eva", "station_name"]]
    if q:
        df = df[df["station_name"].str.contains(q, case=False, na=False, regex=False)]
    return df.head(max(1, min(limit, 500))).to_dict("records")


@app.post("/predict", response_model=Prediction)
def predict(event: DelayEvent) -> dict:
    try:
        return get_predictor().predict(event.model_dump())
    except ValueError as e:
        raise HTTPException(422, str(e))
