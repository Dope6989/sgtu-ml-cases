"""Pre-release scenario comparison for the Kaggle games case."""

from contextlib import asynccontextmanager
from math import isfinite
from pathlib import Path
from threading import Lock

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict

from leaderboard.v7 import predict as score_games
from scenarios import build_form


ROOT = Path(__file__).resolve().parent
SITE = ROOT / "site"
TITLE = "Сценарии релиза"


class Comparison(BaseModel):
    model_config = ConfigDict(extra="forbid")

    left: dict
    right: dict


class Prediction(BaseModel):
    target: float


@asynccontextmanager
async def lifespan(app):
    bundle = joblib.load(ROOT / "leaderboard" / "model.joblib")
    app.state.bundle = bundle
    app.state.form = build_form(bundle["input_columns"])
    # v7 sets native library thread limits around prediction, so keep those calls sequential.
    app.state.prediction_lock = Lock()
    yield


app = FastAPI(title=TITLE, lifespan=lifespan)
app.mount("/assets", StaticFiles(directory=SITE / "assets"), name="assets")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(SITE / "index.html")


@app.get("/form", include_in_schema=False)
def form(request: Request):
    return {"title": TITLE, "task": "games", "labels": {}, **request.app.state.form}


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model": request.app.state.bundle["name"]}


def validate_profile(profile, fields):
    if set(profile) - fields.keys():
        raise HTTPException(422, detail=["Используйте только параметры из формы."])
    errors = []
    for name, value in profile.items():
        if value is None:
            continue
        field = fields[name]
        if field["kind"] == "number":
            if type(value) not in (int, float) or (type(value) is float and not isfinite(value)):
                errors.append(f"{field['label']} — введите число.")
                continue
            if value < field.get("min", float("-inf")) or value > field.get("max", float("inf")):
                errors.append(f"{field['label']} — значение вне диапазона формы.")
                continue
            if field.get("step") == 1 and value % 1:
                errors.append(f"{field['label']} — введите целое число.")
                continue
        if "options" in field and value not in field["options"]:
            errors.append(f"{field['label']} — выберите значение из списка.")
    if not any(value is not None for value in profile.values()):
        errors.append("Заполните хотя бы один параметр сценария.")
    if errors:
        raise HTTPException(422, detail=errors)


def score_profiles(profiles, request):
    fields = request.app.state.form["fields"]
    for profile in profiles:
        validate_profile(profile, fields)
    rows = pd.DataFrame(profiles, columns=list(fields))
    for name, field in fields.items():
        if field["kind"] == "number":
            rows[name] = rows[name].astype(float)
    with request.app.state.prediction_lock:
        scores = score_games(request.app.state.bundle, rows)
    return [Prediction(target=float(score)) for score in scores]


@app.post("/predict", response_model=Prediction)
def predict(payload: dict, request: Request):
    return score_profiles([payload], request)[0]


@app.post("/compare", response_model=list[Prediction])
def compare(payload: Comparison, request: Request):
    return score_profiles([payload.left, payload.right], request)
