"""Local demo of hourly demand on the competition weather calendar."""

from contextlib import asynccontextmanager

import joblib
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from train import ROOT, predict_rentals


class RentalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    day: int = Field(ge=1, le=365)
    hour: int = Field(ge=0, le=23)


class RentalPrediction(BaseModel):
    predicted_rentals: float
    open: bool
    temperature_c: float


@asynccontextmanager
async def lifespan(app):
    app.state.bundle = joblib.load(ROOT / "model.joblib")
    yield


app = FastAPI(title="Прогноз спроса на велопрокат", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(ROOT / "index.html")


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model": request.app.state.bundle["name"]}


@app.post("/predict", response_model=RentalPrediction)
def predict(profile: RentalRequest, request: Request):
    bundle = request.app.state.bundle
    rows = bundle["calendar"].loc[[(profile.day, profile.hour)]]
    return RentalPrediction(
        predicted_rentals=float(predict_rentals(bundle["models"], rows)[0]),
        open=bool(rows.open.iloc[0]),
        temperature_c=float(rows.temp.iloc[0]),
    )
