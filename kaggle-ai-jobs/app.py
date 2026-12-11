"""Локальная демонстрация модели соревнования."""
from contextlib import asynccontextmanager
import re

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse

from train import CLASS, CONFIG, DAY, HOUR, ROOT, TASK, predict


@asynccontextmanager
async def lifespan(app):
    app.state.bundle = joblib.load(ROOT / "model.joblib")
    yield


app = FastAPI(title=CONFIG["title"], lifespan=lifespan)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "index.html")


@app.get("/form", include_in_schema=False)
def form(request: Request):
    fields = request.app.state.bundle["fields"]
    labels = {}
    if TASK == "jobs":
        dictionary = ROOT / "DATA_DICTIONARY.md"
        if dictionary.exists():
            labels = dict(re.findall(r"^\| `(f\d{2})` \| (.*?) \|$", dictionary.read_text(), re.M))
    return {"title": CONFIG["title"], "task": TASK, "fields": fields, "labels": labels}


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model": request.app.state.bundle["name"]}


@app.post("/predict")
def make_prediction(payload: dict, request: Request):
    bundle = request.app.state.bundle
    fields = bundle["fields"]
    errors = []
    if not payload or not set(payload).issubset(fields):
        errors.append("Укажите профиль с полями из формы.")
    for name, spec in fields.items():
        value = payload.get(name)
        if value is None:
            continue
        if spec["kind"] == "number":
            if type(value) not in (int, float) or not (-float("inf") < value < float("inf")):
                errors.append(f"{name} — требуется конечное число.")
            elif (name == HOUR and (value % 1 or not 0 <= value <= 23)
                  or name == DAY and (value % 1 or not 1 <= value <= 365)):
                errors.append(f"{name} — неверное значение для календаря.")
            elif TASK == "jobs" and not 0 <= value <= 100:
                errors.append(f"{name} — значение должно быть от 0 до 100.")
        elif not isinstance(value, str) or value not in spec["options"]:
            errors.append(f"{name} — выберите значение из списка.")
    if TASK == "bikes" and any(payload.get(name) is None for name in (HOUR, DAY, "Работа велопроката")):
        errors.append("Заполните день, час и статус работы велопроката.")
    if not any(value is not None for value in payload.values()):
        errors.append("Заполните хотя бы одно поле.")
    if errors:
        raise HTTPException(422, detail=errors)
    row = pd.DataFrame([{name: payload.get(name) if payload.get(name) is not None
                         else (float("nan") if spec["kind"] == "number" else None)
                         for name, spec in fields.items()}], columns=list(fields))
    score = float(predict(bundle, row)[0])
    if TASK == "bikes":
        return {"predicted_rentals": round(score, 2)}
    if CLASS:
        return {"job_at_risk": int(score >= bundle["threshold"]), "probability": score,
                "threshold": bundle["threshold"]}
    return {"target": score}
