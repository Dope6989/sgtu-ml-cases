"""Local demo of hourly demand on the competition weather calendar."""

from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, Path, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from pathlib import Path as FilePath
from serving import load_bundle, predict_rentals


ROOT = FilePath(__file__).resolve().parent
DAY = "День наблюдения"
WEEKDAYS = ["Понедельник", "Вторник", "Среда", "Четверг", "Пятница", "Суббота", "Воскресенье"]
SITE = ROOT / "site"
DEMOS = {172: "Сухой будний день", 212: "Дождливый выходной", 132: "Прокат закрыт"}


class RentalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    day: int = Field(ge=1, le=365)
    hour: int = Field(ge=0, le=23)


class RentalPrediction(BaseModel):
    predicted_rentals: float
    open: bool
    temperature_c: float


class DayInfo(BaseModel):
    day: int
    weekday: str
    holiday: bool
    rain_mm: float
    temperature_c: float
    open_hours: int


class HourInfo(RentalPrediction):
    hour: int
    rain_mm: float


class DayForecast(DayInfo):
    hours: list[HourInfo]


def describe_days(calendar):
    days = calendar.groupby(level=DAY).agg(
        dow=("dow", "first"), holiday=("holiday", "first"),
        rain=("rain", "sum"), temp=("temp", "mean"), open_hours=("open", "sum"),
    )
    return {
        day: DayInfo(day=day, weekday=WEEKDAYS[int(row.dow)], holiday=row.holiday,
                     rain_mm=row.rain, temperature_c=row.temp, open_hours=row.open_hours)
        for day, row in days.iterrows()
    }


@asynccontextmanager
async def lifespan(app):
    app.state.bundle = load_bundle(ROOT / "final")
    app.state.days = describe_days(app.state.bundle["calendar"])
    yield


app = FastAPI(title="Прогнозирование спроса на велопрокат", lifespan=lifespan)
app.mount("/assets", StaticFiles(directory=SITE / "assets"), name="assets")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(SITE / "index.html")


@app.get("/model", include_in_schema=False)
def model_page():
    return FileResponse(SITE / "model.html")


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model": request.app.state.bundle["name"], "public_mae": 57.39542}


@app.get("/days")
def days(request: Request):
    return {"days": list(request.app.state.days.values()),
            "examples": [{"day": day, "label": label} for day, label in DEMOS.items()]}


@app.get("/forecast/{day}", response_model=DayForecast)
def forecast(day: Annotated[int, Path(ge=1, le=365)], request: Request):
    bundle = request.app.state.bundle
    rows = bundle["calendar"].xs(day, level=DAY, drop_level=False)
    predictions = predict_rentals(bundle, rows)
    hours = [HourInfo(hour=hour, predicted_rentals=prediction, open=is_open, temperature_c=temp, rain_mm=rain)
             for (_, hour), prediction, is_open, temp, rain in
             zip(rows.index, predictions, rows.open, rows.temp, rows.rain, strict=True)]
    return DayForecast(**request.app.state.days[day].model_dump(), hours=hours)


@app.post("/predict", response_model=RentalPrediction)
def predict(profile: RentalRequest, request: Request):
    bundle = request.app.state.bundle
    rows = bundle["calendar"].xs(profile.day, level=DAY, drop_level=False)
    return RentalPrediction(
        predicted_rentals=float(predict_rentals(bundle, rows)[profile.hour]),
        open=bool(rows.open.iloc[profile.hour]),
        temperature_c=float(rows.temp.iloc[profile.hour]),
    )
