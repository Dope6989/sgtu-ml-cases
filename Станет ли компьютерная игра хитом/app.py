"""Pre-release scenario comparison for the Kaggle games case."""

from contextlib import asynccontextmanager
from hashlib import file_digest
from html import escape
from math import isfinite
from os import getenv
from pathlib import Path
from string import Template
from threading import Lock

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, HttpUrl

from final.inference import predict as score_games
from scenarios import EXTRA_AGE_RATINGS, build_form


ROOT = Path(__file__).resolve().parent
SITE = ROOT / "site"
TITLE = "Станет ли компьютерная игра хитом?"
DEFAULT_MODEL_PATH = Path("final/game_1_fint.joblib")


class Comparison(BaseModel):
    model_config = ConfigDict(extra="forbid")

    left: dict
    right: dict


class Prediction(BaseModel):
    target: float


class ModelLink(BaseModel):
    label: str
    url: HttpUrl


class ModelMetadata(BaseModel):
    sha256: str
    name: str
    description: str
    roc_auc: str | None = None
    links: list[ModelLink] = Field(default_factory=list)


def model_metadata(model_path):
    try:
        metadata = ModelMetadata.model_validate_json(model_path.with_suffix(".json").read_bytes())
    except (OSError, ValueError):
        return None
    with model_path.open("rb") as model_file:
        digest = file_digest(model_file, "sha256").hexdigest()
    return metadata if metadata.sha256 == digest else None


def render_product_page(model_path, model_name):
    metadata = model_metadata(model_path)
    sources = []
    if metadata:
        for link in metadata.links:
            sources.append(f'<a href="{escape(str(link.url))}">{escape(link.label)}</a>')
    sources.append('<a href="https://github.com/Dope6989/sgtu-ml-cases/tree/main/Станет%20ли%20компьютерная%20игра%20хитом/final">Материалы моделей в репозитории</a>')
    sources.append('<a href="https://www.kaggle.com/competitions/case3-game/leaderboard">Лидерборд Kaggle</a>')
    metric = metadata.roc_auc if metadata else None
    score = f'<strong>{escape(metric)}</strong> · ROC-AUC на публичном лидерборде.' if metric else (
        "Для загруженной версии результат на Kaggle не указан."
    )
    template = Template((SITE / "product.html").read_text(encoding="utf-8"))
    return template.substitute(
        model_name=escape(metadata.name if metadata else model_name),
        model_description=escape(metadata.description if metadata else "Описание для загруженной версии пока не добавлено."),
        model_score=score,
        model_links="\n          ".join(sources),
    )


@asynccontextmanager
async def lifespan(app):
    model_path = ROOT / Path(getenv("GAMES_MODEL_PATH") or DEFAULT_MODEL_PATH)
    bundle = joblib.load(model_path)
    if "base" in bundle:
        bundle["input_columns"] = bundle["base"]["input_columns"]
        bundle["name"] = "game-" + bundle["best"]
    app.state.bundle = bundle
    app.state.product_html = render_product_page(model_path, bundle["name"])
    app.state.form = build_form(bundle["input_columns"])
    # v7 sets native library thread limits around prediction, so keep those calls sequential.
    app.state.prediction_lock = Lock()
    yield


app = FastAPI(title=TITLE, lifespan=lifespan)
app.mount("/assets", StaticFiles(directory=SITE / "assets"), name="assets")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(SITE / "index.html")


@app.get("/product", response_class=HTMLResponse, include_in_schema=False)
def product_page(request: Request):
    return HTMLResponse(request.app.state.product_html, headers={"Cache-Control": "no-cache"})


@app.get("/form", include_in_schema=False)
def form(request: Request):
    return {"title": TITLE, "task": "games", "labels": {}, "model": request.app.state.bundle["name"], **request.app.state.form}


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
        if "custom_max_length" in field:
            if not isinstance(value, str) or not 1 <= len(value.strip()) <= field["custom_max_length"]:
                errors.append(f"{field['label']} — укажите название до {field['custom_max_length']} символов.")
        elif "options" in field and value not in field["options"]:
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
    for name, key in request.app.state.bundle["input_columns"].items():
        if key == "engine":
            options = fields[name]["options"]
            rows[name] = rows[name].map(lambda value: value if pd.isna(value) or value in options else "Other")
        elif key == "age":
            rows[name] = rows[name].replace(EXTRA_AGE_RATINGS)
    rows = rows.infer_objects()
    with request.app.state.prediction_lock:
        scores = score_games(request.app.state.bundle, rows)
    return [Prediction(target=float(score)) for score in scores]


@app.post("/predict", response_model=Prediction)
def predict(payload: dict, request: Request):
    return score_profiles([payload], request)[0]


@app.post("/compare", response_model=list[Prediction])
def compare(payload: Comparison, request: Request):
    return score_profiles([payload.left, payload.right], request)


class GroupComparison(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profiles: list[dict] = Field(min_length=2)


@app.post("/compare-many", response_model=list[Prediction])
def compare_many(payload: GroupComparison, request: Request):
    return score_profiles(payload.profiles, request)
