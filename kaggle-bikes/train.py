"""Train the notebook's two-model CatBoost ensemble and save the demo calendar."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent
DAY, HOUR, OPEN = "День наблюдения", "Час", "Работа велопроката"
TARGET = "Количество аренд"
RAW_COLUMNS = {
    "Температура воздуха, °C": "temp",
    "Влажность, %": "humidity",
    "Скорость ветра, м/с": "wind",
    "Видимость, м": "visibility",
    "Температура точки росы, °C": "dew",
    "Солнечная радиация, МДж/м²": "solar",
    "Количество осадков, мм": "rain",
    "Высота снежного покрова, см": "snow",
}
WEEKDAYS = ["Понедельник", "Вторник", "Среда", "Четверг", "Пятница", "Суббота", "Воскресенье"]
LIMITS = {
    "temp": (-30, 45), "humidity": (10, 100), "wind": (0, 15), "visibility": (100, 20000),
    "dew": (-38, 35), "solar": (0, 4), "rain": (0, 40), "snow": (0, 15),
}
ANALOG_COLUMNS = ["dry_typical", "dry_near", "weather_typical", "weather_near"]
OFFSET = 35.0
MODEL_NAME = "Ансамбль двух CatBoost"


def clean_weather(rows):
    rows = rows.loc[rows[HOUR].between(0, 23)].rename(columns=RAW_COLUMNS).copy()
    for column, (low, high) in LIMITS.items():
        rows[column] = rows[column].where(rows[column].between(low, high))
    rows["temp"] = (rows["Температура воздуха, К"] - 273.15).combine_first(rows.temp)
    rows["wind"] = (rows["Скорость ветра, км/ч"] / 3.6).combine_first(rows.wind)
    groups = rows.groupby([DAY, HOUR], sort=True)
    if TARGET in rows and groups[TARGET].nunique().gt(1).any():
        raise ValueError("Training duplicates disagree on the rental count.")
    result = groups.first()
    saturation = np.log(result.humidity / 100) + 17.625 * result.temp / (243.04 + result.temp)
    expected_dew = 243.04 * saturation / (17.625 - saturation)
    bad_dew = result.dew.gt(result.temp + 0.1) | result.dew.sub(expected_dew).abs().gt(2)
    result["dew"] = result.dew.mask(bad_dew).fillna(expected_dew)
    return result


def calendar_features(days):
    expected = pd.MultiIndex.from_product([range(1, 366), range(24)], names=[DAY, HOUR])
    if not days.index.equals(expected):
        raise ValueError("The competition calendar must contain all 365 days and 24 hours per day.")
    hours = days.index.get_level_values(HOUR)
    track = days[list(RAW_COLUMNS.values())].copy()
    for column in track:
        original = track[column]
        series = original.interpolate(limit_direction="both")
        if column in ("rain", "snow"):
            adjacent = original.shift().add(original.shift(-1)).div(2)
            series = original.fillna(adjacent).fillna(series)
        if column == "solar":
            series = series.mask(original.isna() & hours.isin([*range(6), *range(20, 24)]), 0.0)
        track[column] = series

    out = track.reset_index()
    out["dow"] = pd.Categorical(days["День недели"], categories=WEEKDAYS, ordered=True).codes
    out["holiday"] = days["Праздничный день"].eq("Да").to_numpy()
    out["off"] = out.holiday | out.dow.ge(5)
    out["open"] = days[OPEN].eq("Да").to_numpy()
    out["vapor_deficit"] = out.temp - out.dew
    out["feels_like"] = out.temp - np.maximum(0, 12 - out.temp) * out.wind * 0.025
    out["work_hour"] = out[HOUR] + 24 * out.off
    out["weekday_hour"] = out[HOUR] + 24 * out.dow
    out["day_sin"] = np.sin(out[DAY] * 2 * np.pi / 365)
    out["day_cos"] = np.cos(out[DAY] * 2 * np.pi / 365)
    out["hour_sin"] = np.sin(out[HOUR] * 2 * np.pi / 24)
    out["hour_cos"] = np.cos(out[HOUR] * 2 * np.pi / 24)
    out["morning_commute"] = np.maximum(0, 1 - abs(out[HOUR] - 8) / 3) * ~out.off
    out["evening_commute"] = np.maximum(0, 1 - abs(out[HOUR] - 18) / 4) * ~out.off
    out["dry"] = out.rain.lt(0.05)

    added = {}
    for column in ("temp", "humidity", "wind", "rain", "solar", "visibility", "snow"):
        for statistic in ("mean", "max"):
            added[f"{column}_day_{statistic}"] = track[column].groupby(level=DAY).transform(statistic).to_numpy()
    for column in ("rain", "solar", "temp", "humidity", "visibility"):
        for lag in (-2, -1, 1, 2):
            added[f"{column}_lag{lag}"] = track[column].shift(lag).bfill().ffill().to_numpy()
    previous_rain = track.rain.shift()
    next_rain = track.rain.iloc[::-1].shift()
    for window in (2, 4, 8, 24):
        added[f"rain_previous_{window}"] = previous_rain.rolling(window, min_periods=1).sum().fillna(0).to_numpy()
    for window in (2, 4, 8):
        added[f"rain_next_{window}"] = next_rain.rolling(window, min_periods=1).sum().fillna(0).iloc[::-1].to_numpy()
    for column in ("rain", "temp", "solar"):
        for suffix, span in (("morning", range(6, 11)), ("afternoon", range(11, 16)), ("evening", range(16, 22))):
            values = track.loc[hours.isin(span), column].groupby(level=DAY).mean()
            added[f"{column}_{suffix}"] = out[DAY].map(values).to_numpy()
    added["prev_day_rain"] = out[DAY].map(track.rain.groupby(level=DAY).sum().shift().bfill()).to_numpy()
    return pd.concat([out, pd.DataFrame(added)], axis=1).set_index([DAY, HOUR])


def analog_features(reference, targets, query):
    result = np.zeros((len(query), len(ANALOG_COLUMNS)))
    for hour in range(24):
        eligible = (reference.index.get_level_values(HOUR) == hour) & reference.open
        selected = query.index.get_level_values(HOUR) == hour
        if not selected.any():
            continue
        known, current = reference.loc[eligible], query.loc[selected]
        date_known = known.index.get_level_values(DAY).to_numpy()
        date_current = current.index.get_level_values(DAY).to_numpy()
        day_distance = abs(date_current[:, None] - date_known)
        same_type = current.off.to_numpy()[:, None] == known.off.to_numpy()
        same_weekday = current.dow.to_numpy()[:, None] == known.dow.to_numpy()
        same_holiday = current.holiday.to_numpy()[:, None] == known.holiday.to_numpy()
        restriction = 3.8 * ~same_type + 0.7 * ~same_weekday + 0.4 * ~same_holiday
        distance = restriction + day_distance / 20

        def weather_difference(column):
            return abs(current[column].to_numpy()[:, None] - known[column].to_numpy())

        weather = weather_difference("temp") / 8 + weather_difference("temp_day_mean") / 9
        weather += weather_difference("humidity") / 42 + weather_difference("solar") / 1.8
        damp_known = np.log1p(known.rain.to_numpy() + known.rain_previous_4.to_numpy() * 0.30)
        damp_current = np.log1p(current.rain.to_numpy() + current.rain_previous_4.to_numpy() * 0.30)
        damp_distance = abs(damp_current[:, None] - damp_known)
        values = targets[eligible]
        distances = (
            distance + 3.5 * damp_known,
            restriction + day_distance / 8 + 4.5 * damp_known,
            distance + weather + 2.7 * damp_distance,
            restriction + day_distance / 12 + 0.5 * weather + 2.3 * damp_distance,
        )
        for index, measure in enumerate(distances):
            # A row's own day cannot contribute historical demand features.
            measure[day_distance == 0] = np.inf
            count = min(len(values), 20)
            nearest = np.argpartition(measure, count - 1, axis=1)[:, :count]
            local = np.take_along_axis(measure, nearest, axis=1)
            weights = np.exp(-(local - local.min(axis=1, keepdims=True)))
            result[selected, index] = (weights * values[nearest]).sum(axis=1) / weights.sum(axis=1)
    return query.join(pd.DataFrame(result, index=query.index, columns=ANALOG_COLUMNS))


def fit_models(reference, targets):
    prepared = analog_features(reference, targets, reference).reset_index()
    observed = reference.open.to_numpy()
    common = dict(iterations=1050, learning_rate=0.045, random_seed=42, thread_count=1,
                  l2_leaf_reg=6, rsm=0.85, verbose=False, allow_writing_files=False)
    demand = CatBoostRegressor(depth=7, loss_function="MAE", **common)
    weather = CatBoostRegressor(depth=6, loss_function="RMSE", **common)
    demand.fit(prepared.loc[observed].drop(columns="open"), targets[observed])
    weather.fit(
        prepared.loc[observed].drop(columns=["open", *ANALOG_COLUMNS]),
        np.log((targets[observed] + OFFSET) / OFFSET),
        sample_weight=np.sqrt(np.clip(targets[observed], 50, 1800) / 450),
    )
    return demand, weather


def predict_rentals(models, prepared):
    demand, weather = models
    rows = prepared.reset_index()
    absolute = demand.predict(rows[demand.feature_names_], thread_count=1)
    relative = weather.predict(rows[weather.feature_names_], thread_count=1)
    from_weather = np.exp(relative) * OFFSET - OFFSET
    forecast = 0.5 * (np.maximum(0, absolute) + np.maximum(0, from_weather))
    return np.where(rows.open, forecast, 0.0)


def train_model(data_dir):
    train, test, template = (pd.read_csv(data_dir / name) for name in (
        "train.csv", "test.csv", "sample_submission.csv",
    ))
    if not set(train[DAY]).isdisjoint(test[DAY]):
        raise ValueError("Training and test observation days must be distinct.")
    if not test.id.is_unique or not template.id.is_unique or set(test.id) != set(template.id):
        raise ValueError("Test IDs differ from the submission template.")
    training = clean_weather(train)
    annual_weather = pd.concat([training.drop(columns=TARGET), clean_weather(test)]).sort_index()
    calendar = calendar_features(annual_weather)
    reference = calendar.loc[training.index]
    targets = training[TARGET].to_numpy()
    groups = reference.index.get_level_values(DAY)
    fit, validation = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(
        reference, targets, groups,
    ))
    with threadpool_limits(limits=1):
        validation_models = fit_models(reference.iloc[fit], targets[fit])
        validation_rows = analog_features(reference.iloc[fit], targets[fit], reference.iloc[validation])
        validation_forecast = predict_rentals(validation_models, validation_rows)
        models = fit_models(reference, targets)
        prepared = analog_features(reference, targets, calendar)
        test_rows = prepared.loc[pd.MultiIndex.from_frame(test[[DAY, HOUR]])]
        forecast = predict_rentals(models, test_rows)
    if not np.isfinite(forecast).all():
        raise ValueError("The ensemble returned non-finite values.")
    submission = template.assign(**{TARGET: template.id.map(pd.Series(forecast, index=test.id))})
    metrics = {
        "validation_mae": float(mean_absolute_error(targets[validation], validation_forecast)),
        "validation_days": int(groups[validation].nunique()),
        "validation_seed": 42,
        "training_days": int(groups.nunique()),
        "submission_rows": len(submission),
    }
    return {"name": MODEL_NAME, "models": models, "calendar": prepared}, submission, metrics


def main():
    bundle, submission, metrics = train_model(ROOT / "data")
    joblib.dump(bundle, ROOT / "model.joblib", compress=3)
    submission.to_csv(ROOT / "submission.csv", index=False)
    report = json.dumps(metrics, ensure_ascii=False, indent=2) + "\n"
    (ROOT / "metrics.json").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
