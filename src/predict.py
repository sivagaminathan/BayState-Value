"""FastAPI prediction service for BayState Value.

Loads ``models/model.bin`` (``DictVectorizer`` + ``XGBRegressor``) and exposes:
- ``GET /health``: Liveness & model readiness check.
- ``POST /predict``: Predicts fair market value and compares against asking price.
"""

import os
import pickle
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.bin"
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))


class PropertyRequest(BaseModel):
    """Input schema for property valuation."""

    town: str = Field(..., example="Cambridge", description="Greater Boston town or city")
    zip_code: str = Field(..., example="02139", description="5-digit Massachusetts ZIP code")
    property_type: Literal["Single Family", "Condo", "Townhouse", "Multi-Family"] = Field(
        ..., example="Condo"
    )
    bedrooms: int = Field(..., ge=0, le=15, example=2)
    bathrooms: float = Field(..., ge=0.5, le=15.0, example=2.0)
    living_sqft: int = Field(..., ge=200, le=20000, example=1250)
    lot_sqft: float = Field(0.0, ge=0.0, le=200000.0, example=0.0)
    year_built: int = Field(..., ge=1700, le=2027, example=2015)
    asking_price: float = Field(..., gt=0.0, example=1050000.0)


class ValuationResponse(BaseModel):
    """Output schema for property valuation and deal verdict."""

    predicted_price: float
    asking_price: float
    price_delta: float
    delta_pct: float
    verdict: Literal["Underpriced Deal", "Fair Market", "Overpriced"]


app = FastAPI(
    title="BayState Value API",
    description="Greater Boston residential real estate valuation & deal-finder API",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_model_bundle = None


def get_model():
    """Lazy-load the (DictVectorizer, model) tuple from disk."""
    global _model_bundle
    if _model_bundle is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model file not found at {MODEL_PATH}. Run `uv run python src/train.py` first."
            )
        with open(MODEL_PATH, "rb") as f_in:
            _model_bundle = pickle.load(f_in)
    return _model_bundle


@app.on_event("startup")
def startup_event() -> None:
    """Pre-load the model on startup if available."""
    if MODEL_PATH.exists():
        get_model()


@app.get("/")
def root() -> dict[str, object]:
    """Root endpoint listing available API routes."""
    return {
        "service": "BayState Value API",
        "docs": "/docs",
        "health": "/health",
        "predict": "POST /predict",
    }


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint."""
    model_exists = MODEL_PATH.exists()
    return {
        "status": "ok" if model_exists else "model_missing",
        "model_path": str(MODEL_PATH),
    }


@app.post("/predict", response_model=ValuationResponse)
def predict(property_data: PropertyRequest) -> ValuationResponse:
    """Predict fair market value and return deal verdict."""
    try:
        dv, model = get_model()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    features = {
        "town": property_data.town,
        "zip_code": property_data.zip_code,
        "property_type": property_data.property_type,
        "bedrooms": property_data.bedrooms,
        "bathrooms": property_data.bathrooms,
        "living_sqft": property_data.living_sqft,
        "lot_sqft": property_data.lot_sqft,
        "year_built": property_data.year_built,
    }

    X = dv.transform([features])
    pred_log = model.predict(X)[0]
    predicted_price = round(float(np.expm1(pred_log)), 2)

    asking_price = float(property_data.asking_price)
    price_delta = round(asking_price - predicted_price, 2)
    delta_pct = round((price_delta / predicted_price) * 100.0, 2)

    if delta_pct < -5.0:
        verdict = "Underpriced Deal"
    elif delta_pct > 5.0:
        verdict = "Overpriced"
    else:
        verdict = "Fair Market"

    return ValuationResponse(
        predicted_price=predicted_price,
        asking_price=asking_price,
        price_delta=price_delta,
        delta_pct=delta_pct,
        verdict=verdict,
    )
