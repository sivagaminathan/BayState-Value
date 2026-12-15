"""FastAPI prediction & comparable-sales service for BayState Value v2.

Loads ``models/model.bin`` and ``data/boston_housing.csv`` and exposes:
- ``GET /health``: Liveness & model/comps readiness check.
- ``POST /predict``: Predicts market sale price, deal verdict, and top 5 sold comps.
"""

import os
import pickle
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(PROJECT_ROOT / "models" / "model.bin")))
DATA_PATH = Path(os.getenv("DATA_PATH", str(PROJECT_ROOT / "data" / "boston_housing.csv")))

COMP_NUM_COLS = ["living_sqft", "stories", "year_built", "rooms", "lot_sqft"]
COMP_WEIGHTS = np.array([2.5, 2.0, 1.0, 1.0, 0.5])


class PropertyRequest(BaseModel):
    """Input schema for property valuation and comps lookup."""

    town: str = Field(..., example="Cambridge", description="Greater Boston town or city")
    zip_code: str = Field(..., example="02139", description="5-digit Massachusetts ZIP code")
    property_type: Literal["Single Family", "Condo", "Townhouse", "Multi-Family"] = Field(
        ..., example="Condo"
    )
    style: str | None = Field(
        None, example=None, description="Optional architectural style (e.g., Ranch, Colonial, Cape)"
    )
    rooms: int = Field(5, ge=1, le=20, example=5)
    stories: float = Field(1.0, ge=1.0, le=10.0, example=1.0)
    living_sqft: int = Field(..., ge=300, le=20000, example=1250)
    lot_sqft: float = Field(0.0, ge=0.0, le=200000.0, example=0.0)
    year_built: int = Field(..., ge=1700, le=2027, example=2015)
    asking_price: float = Field(..., gt=0.0, example=1050000.0)
    assessed_value: float | None = Field(
        None, ge=0.0, example=None, description="Optional municipal assessed value (not used in prediction)"
    )


class ComparableProperty(BaseModel):
    """Recently sold comparable property from MassGIS."""

    address: str
    town: str
    zip_code: str
    property_type: str
    style: str
    stories: float
    sale_date: str
    sale_price: float
    assessed_value: float
    living_sqft: int
    year_built: int
    price_per_sqft: float


class ValuationResponse(BaseModel):
    """Output schema for market sale valuation, deal verdict, and sold comps."""

    predicted_price: float
    asking_price: float
    price_delta: float
    delta_pct: float
    verdict: Literal["Underpriced Deal", "Fair Market", "Overpriced"]
    comp_low: float
    comp_median: float
    comp_high: float
    comps: list[ComparableProperty]


app = FastAPI(
    title="BayState Value API (v2 Comps)",
    description="Greater Boston real sold-price valuation & comparable-sales API",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_model_bundle = None
_comps_df = None


def get_model() -> dict:
    """Lazy-load the model bundle from disk."""
    global _model_bundle
    if _model_bundle is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model file not found at {MODEL_PATH}. Run `uv run python src/train.py` first."
            )
        with open(MODEL_PATH, "rb") as f_in:
            _model_bundle = pickle.load(f_in)
    return _model_bundle


def get_comps_df() -> pd.DataFrame:
    """Lazy-load the MassGIS sold-properties DataFrame for comps lookup."""
    global _comps_df
    if _comps_df is None:
        if not DATA_PATH.exists():
            raise FileNotFoundError(
                f"Dataset not found at {DATA_PATH}. Run `uv run python src/download_data.py` first."
            )
        df = pd.read_csv(DATA_PATH, dtype={"zip_code": str, "sale_date": str})
        df["price_per_sqft"] = df["price"] / df["living_sqft"]
        _comps_df = df
    return _comps_df


def find_comparables(property_data: PropertyRequest, k: int = 5) -> pd.DataFrame:
    """Find top-k recently sold comparable properties with style/stories fallback."""
    df = get_comps_df()
    town_norm = property_data.town.strip().title()
    zip_norm = property_data.zip_code.strip().zfill(5)[:5]
    style_norm = property_data.style.strip().title() if property_data.style else None

    base_zip = df[(df["zip_code"] == zip_norm) & (df["property_type"] == property_data.property_type)]
    base_town = df[(df["town"] == town_norm) & (df["property_type"] == property_data.property_type)]
    base_type = df[df["property_type"] == property_data.property_type]

    # Progressive fallback: (1) ZIP + style/stories -> (2) town + style/stories -> (3) ZIP -> (4) town -> (5) type
    candidates: list[pd.DataFrame] = []
    if style_norm:
        candidates.extend([
            base_zip[base_zip["style"].str.contains(style_norm, case=False, na=False)],
            base_town[base_town["style"].str.contains(style_norm, case=False, na=False)],
        ])
    candidates.extend([
        base_zip[(base_zip["stories"] - property_data.stories).abs() <= 0.5],
        base_town[(base_town["stories"] - property_data.stories).abs() <= 0.5],
        base_zip,
        base_town,
        base_type,
        df,
    ])

    pool = next((c for c in candidates if len(c) >= k), df)
    if pool.empty:
        pool = df

    scaler = StandardScaler()
    X_pool = scaler.fit_transform(pool[COMP_NUM_COLS].values)
    X_q = scaler.transform(
        [[
            property_data.living_sqft,
            property_data.stories,
            property_data.year_built,
            property_data.rooms,
            property_data.lot_sqft,
        ]]
    )

    nn = NearestNeighbors(n_neighbors=min(k, len(pool)))
    nn.fit(X_pool * COMP_WEIGHTS)
    _, idxs = nn.kneighbors(X_q * COMP_WEIGHTS)
    return pool.iloc[idxs[0]].copy()


@app.on_event("startup")
def startup_event() -> None:
    """Pre-load the model and comps dataset on startup if available."""
    if MODEL_PATH.exists():
        get_model()
    if DATA_PATH.exists():
        get_comps_df()


@app.get("/")
def root() -> dict[str, object]:
    """Root endpoint listing available API routes."""
    return {
        "service": "BayState Value API",
        "docs": "/docs",
        "health": "/health",
        "predict": "POST /predict",
    }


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
    data_exists = DATA_PATH.exists()
    return {
        "status": "ok" if (model_exists and data_exists) else "missing_artifacts",
        "model_path": str(MODEL_PATH),
        "data_path": str(DATA_PATH),
    }


@app.post("/predict", response_model=ValuationResponse)
def predict(property_data: PropertyRequest) -> ValuationResponse:
    """Predict market sale price, deal verdict, and return top 5 sold comps."""
    try:
        bundle = get_model()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    features = {
        "town": property_data.town.strip().title(),
        "zip_code": property_data.zip_code.strip().zfill(5)[:5],
        "property_type": property_data.property_type,
        "style": property_data.style.strip().title() if property_data.style else "Unknown",
        "rooms": property_data.rooms,
        "stories": property_data.stories,
        "living_sqft": property_data.living_sqft,
        "lot_sqft": property_data.lot_sqft,
        "year_built": property_data.year_built,
    }

    X = bundle["dv_base"].transform([features])
    log_pred = bundle["model_base"].predict(X)[0]

    ml_price = float(np.expm1(log_pred))

    comps_df = find_comparables(property_data, k=5)
    comp_low = float(comps_df["price_per_sqft"].quantile(0.25) * property_data.living_sqft)
    comp_median = float(comps_df["price_per_sqft"].median() * property_data.living_sqft)
    comp_high = float(comps_df["price_per_sqft"].quantile(0.75) * property_data.living_sqft)

    # Blend ML prediction with empirical comps median so valuation stays grounded in local sales
    predicted_price = 0.5 * ml_price + 0.5 * comp_median
    asking_price = float(property_data.asking_price)
    price_delta = asking_price - predicted_price
    delta_pct = (price_delta / predicted_price) * 100.0 if predicted_price > 0 else 0.0

    if delta_pct < -5.0:
        verdict = "Underpriced Deal"
    elif delta_pct > 5.0:
        verdict = "Overpriced"
    else:
        verdict = "Fair Market"

    comps_list = [
        ComparableProperty(
            address=str(row["address"]),
            town=str(row["town"]),
            zip_code=str(row["zip_code"]),
            property_type=str(row["property_type"]),
            style=str(row.get("style", "Unknown")),
            stories=float(row.get("stories", 1.0)),
            sale_date=str(row["sale_date"]),
            sale_price=round(float(row["price"]), 2),
            assessed_value=round(float(row["assessed_value"]), 2),
            living_sqft=int(row["living_sqft"]),
            year_built=int(row["year_built"]),
            price_per_sqft=round(float(row["price_per_sqft"]), 2),
        )
        for _, row in comps_df.iterrows()
    ]

    return ValuationResponse(
        predicted_price=round(predicted_price, 2),
        asking_price=round(asking_price, 2),
        price_delta=round(price_delta, 2),
        delta_pct=round(delta_pct, 2),
        verdict=verdict,
        comp_low=round(comp_low, 2),
        comp_median=round(comp_median, 2),
        comp_high=round(comp_high, 2),
        comps=comps_list,
    )
