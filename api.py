
import os
import pickle
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from ml.features import RAW_FEATURES


MODEL_PATH = Path(os.getenv("MODEL_PATH", "/models/model.pkl"))
MODEL_VERSION = "catboost-ensemble-v1"


class ListingInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    snapshot_date: date = Field(strict=False)

    latitude: FiniteFloat = Field(ge=-90, le=90)
    longitude: FiniteFloat = Field(ge=-180, le=180)

    accommodates: FiniteFloat = Field(gt=0)
    bathrooms: FiniteFloat | None = Field(default=None, ge=0)
    bedrooms: FiniteFloat | None = Field(default=None, ge=0)
    beds: FiniteFloat | None = Field(default=None, ge=0)
    minimum_nights: FiniteFloat | None = Field(default=None, gt=0)

    neighbourhood_cleansed: str | None = None
    property_type: str | None = None
    room_type: str | None = None


class PredictionOutput(BaseModel):
    predicted_price: FiniteFloat
    currency: str = "GBP"
    model_version: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Модель не найдена: {MODEL_PATH}")

    with MODEL_PATH.open("rb") as file:
        app.state.model = pickle.load(file)

    print(f"Модель загружена: {MODEL_PATH}")

    yield

    app.state.model = None


app = FastAPI(
    title="London Rental Price API",
    description="API для прогнозирования стоимости аренды недвижимости в Лондоне",
    version="1.0.0",
    lifespan=lifespan,
)


def get_model():
    model = getattr(app.state, "model", None)

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Модель недоступна"
        )

    return model


@app.get("/health")
def health():
    return {"status": "alive"}


@app.get("/ready")
def ready():
    get_model()
    return {"status": "ready"}


@app.get("/model")
def model_info():
    get_model()

    return {
        "model_version": MODEL_VERSION,
        "model_type": "CatBoostRegressor Ensemble",
        "target": "price",
        "currency": "GBP",
        "features": RAW_FEATURES,
    }


@app.post("/predict", response_model=PredictionOutput)
def predict(item: ListingInput):
    model = get_model()

    X = pd.DataFrame(
        [item.model_dump()],
        columns=RAW_FEATURES
    )

    prediction = float(model.predict(X)[0])

    return {
        "predicted_price": prediction,
        "currency": "GBP",
        "model_version": MODEL_VERSION,
    }
