"""Учебный прототип прогнозирования по одному синтетическому профилю."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from threadpoolctl import threadpool_limits

from features import FEATURES
from serving import predict_risk

ROOT = Path(__file__).resolve().parent
Binary = Annotated[int, Field(strict=True, ge=0, le=1)]
Category = Annotated[str, Field(strict=True, min_length=1, max_length=100)]
Percent = Annotated[float, Field(strict=True, ge=0, le=100)]
Gpa = Annotated[float, Field(strict=True, ge=0, le=4)]
Hours = Annotated[float, Field(strict=True, ge=0, le=168)]
NonNegative = Annotated[float, Field(strict=True, ge=0)]


class StudentProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    age_at_enrollment: Annotated[int, Field(strict=True, ge=0, le=120)]
    gender: Category
    international: Binary
    first_generation: Binary
    scholarship: Binary
    program: Category
    high_school_gpa: Gpa
    admission_score: Percent
    attendance_pct: Percent
    study_hours_week: Hours
    part_time_job_hours: Hours
    lms_logins_week: NonNegative
    ai_tool_hours_week: Hours
    stress_index: Annotated[float, Field(strict=True, ge=1, le=10)]
    commute_km: NonNegative
    financial_aid_usd_k: NonNegative
    tuition_debt: Binary
    sem1_gpa: Gpa
    sem1_credits_passed_pct: Percent


class Prediction(BaseModel):
    dropout: Literal[0, 1]
    score: float
    threshold: float


@asynccontextmanager
async def lifespan(app):
    bundle = joblib.load(ROOT / "final" / "model.joblib")
    if set(bundle["features"]) != set(FEATURES) or set(StudentProfile.model_fields) != set(FEATURES):
        raise RuntimeError("Схема сохранённой модели несовместима с сервисом.")
    encoder = bundle["members"][0][1].steps[0][1].named_transformers_["category"]
    bundle["categories"] = dict(zip(("gender", "program"), (v.tolist() for v in encoder.categories_), strict=True))
    app.state.bundle = bundle
    yield


app = FastAPI(title="Риск прекращения обучения", version="1.0", lifespan=lifespan)
app.mount("/assets", StaticFiles(directory=ROOT / "site" / "assets"), name="assets")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "site" / "index.html")


@app.get("/model", include_in_schema=False)
def model_page():
    return FileResponse(ROOT / "site" / "model.html")


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model": "student_blend", "public_macro_f1": 0.81827,
            "threshold": request.app.state.bundle["threshold"]}


@app.get("/form-options", include_in_schema=False)
def form_options(request: Request):
    return {
        "categories": request.app.state.bundle["categories"],
        "fields": StudentProfile.model_json_schema()["properties"],
    }


@app.post("/predict", response_model=Prediction)
def predict(profile: StudentProfile, request: Request):
    bundle = request.app.state.bundle
    values = profile.model_dump()
    errors = [
        {"loc": ["body", field], "msg": "Выберите категорию из списка."}
        for field, categories in bundle["categories"].items()
        if values[field] not in categories
    ]
    if errors:
        raise HTTPException(status_code=422, detail=errors)
    row = pd.DataFrame([values], columns=bundle["features"])
    with threadpool_limits(limits=1):
        score = float(predict_risk(bundle, row)[0])
    threshold = bundle["threshold"]
    return Prediction(dropout=int(score >= threshold), score=score, threshold=threshold)
