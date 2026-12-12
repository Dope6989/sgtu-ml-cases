"""Profession assessment and comparison for the Kaggle AI case."""

from contextlib import asynccontextmanager
from math import isfinite
from os import getenv
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict

from leaderboard.winner import scores as ensemble_scores
from profiles import FIELDS, build_form


ROOT = Path(__file__).resolve().parent
SITE = ROOT / "site"
TITLE = "Заменит ли ИИ человека?"
DEFAULT_MODEL_PATH = Path("leaderboard/winner_mix.joblib")


class Comparison(BaseModel):
    model_config = ConfigDict(extra="forbid")

    left: dict
    right: dict


class Prediction(BaseModel):
    job_at_risk: int
    probability: float
    threshold: float


@asynccontextmanager
async def lifespan(app):
    model_path = ROOT / Path(getenv("AI_JOBS_MODEL_PATH") or DEFAULT_MODEL_PATH)
    bundle = joblib.load(model_path)
    if tuple(bundle["features"]) != FIELDS:
        raise RuntimeError("Схема модели не совпадает с формой профессии.")
    if bundle.get("default_method") == "winner_mix":
        bundle["name"] = "winner_mix"
    app.state.bundle = bundle
    app.state.form = build_form((ROOT / "DATA_DICTIONARY.md").read_text(encoding="utf-8"))
    yield


app = FastAPI(title=TITLE, lifespan=lifespan)
app.mount("/assets", StaticFiles(directory=SITE / "assets"), name="assets")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(SITE / "index.html")


@app.get("/model", include_in_schema=False)
def model_page():
    return FileResponse(SITE / "model.html")


@app.get("/form", include_in_schema=False)
def form(request: Request):
    return {"title": TITLE, "task": "jobs", **request.app.state.form}


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model": request.app.state.bundle["name"]}


def validate_profile(profile, fields):
    if set(profile) - fields.keys():
        raise HTTPException(422, detail=["Используйте только характеристики из формы."])
    errors = []
    for key, value in profile.items():
        if value is None:
            continue
        spec = fields[key]
        numeric = type(value) in (int, float) and spec["min"] <= value <= spec["max"]
        if not numeric or not isfinite(value):
            errors.append(f"{spec['label']} — введите число от {spec['min']} до {spec['max']}.")
        elif "options" in spec and value % 1:
            errors.append(f"{spec['label']} — выберите значение из списка.")
    if not any(value is not None for value in profile.values()):
        errors.append("Заполните хотя бы одну характеристику.")
    if errors:
        raise HTTPException(422, detail=errors)


def score_profiles(profiles, request):
    fields = request.app.state.form["fields"]
    bundle = request.app.state.bundle
    for profile in profiles:
        validate_profile(profile, fields)
    frame = pd.DataFrame(profiles, columns=FIELDS, dtype=float)
    if bundle.get("default_method") == "winner_mix":
        scores = ensemble_scores(bundle, frame)["Winner mix"]
    else:
        scores = bundle["model"].predict_proba(frame)[:, 1]
    threshold = bundle["threshold"]
    return [Prediction(job_at_risk=int(score >= threshold), probability=float(score), threshold=threshold)
            for score in scores]


@app.post("/predict", response_model=Prediction)
def predict(payload: dict, request: Request):
    return score_profiles([payload], request)[0]


@app.post("/compare", response_model=list[Prediction])
def compare(payload: Comparison, request: Request):
    return score_profiles([payload.left, payload.right], request)
