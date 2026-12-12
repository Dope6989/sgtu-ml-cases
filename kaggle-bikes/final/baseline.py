"""Calendar and weather context for predicting whole unseen days."""

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import HistGradientBoostingRegressor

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
    "temp": (-30, 45),
    "humidity": (10, 100),
    "wind": (0, 15),
    "visibility": (100, 20000),
    "dew": (-38, 35),
    "solar": (0, 5),
    "rain": (0, 40),
    "snow": (0, 15),
}
OFFSET = 35.0


def clean_weather(rows):
    rows = rows.loc[rows[HOUR].between(0, 23)].rename(columns=RAW_COLUMNS).copy()
    for col, (lower, upper) in LIMITS.items():
        rows[col] = rows[col].where(rows[col].between(lower, upper))
    for col, recovery in (
        ("temp", rows["Температура воздуха, К"] - 273.15),
        ("wind", rows["Скорость ветра, км/ч"] / 3.6),
    ):
        rows[col] = recovery.combine_first(rows[col])
    groups = rows.groupby([DAY, HOUR], sort=True)
    if TARGET in rows:
        assert groups[TARGET].nunique().le(1).all()
    result = groups.first().reset_index()
    saturation = np.log(result["humidity"] / 100) + 17.625 * result.temp / (243.04 + result.temp)
    expected_dew = 243.04 * saturation / (17.625 - saturation)
    bad_dew = result.dew.gt(result.temp + 0.1) | result.dew.sub(expected_dew).abs().gt(2)
    result["dew"] = result.dew.mask(bad_dew).fillna(expected_dew)
    return result


def make_features(train, test):
    tr, te = clean_weather(train), clean_weather(test)
    days = pd.concat([tr, te], ignore_index=True).sort_values([DAY, HOUR]).set_index([DAY, HOUR])
    assert days.index.is_unique and days.index.to_list() == [
        (d, h) for d in range(1, 366) for h in range(24)
    ]
    for col in RAW_COLUMNS.values():
        series = days[col].interpolate(limit_direction="both")
        if col in ("rain", "snow"):
            immediate = days[col].shift().add(days[col].shift(-1)).div(2)
            series = days[col].fillna(immediate).fillna(series)
        if col == "solar":
            series = series.mask(
                days[col].isna() & days.index.get_level_values(HOUR).isin([*range(6), *range(20, 24)]),
                0.0,
            )
        days[col] = series
    track = days[list(RAW_COLUMNS.values())].copy()
    out = days[list(RAW_COLUMNS.values())].reset_index()
    keys = [DAY, HOUR]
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
    for col in ("temp", "humidity", "wind", "rain", "solar", "visibility", "snow"):
        series = track[col]
        for statistic in ("mean", "max"):
            added[f"{col}_day_{statistic}"] = series.groupby(level=DAY).transform(statistic).to_numpy()
    for col in ("rain", "solar", "temp", "humidity", "visibility"):
        series = track[col]
        for lag in (-2, -1, 1, 2):
            added[f"{col}_lag{lag}"] = series.shift(lag).bfill().ffill().to_numpy()
    for before in (2, 4, 8, 24):
        added[f"rain_previous_{before}"] = (
            track.rain.shift().rolling(before, min_periods=1).sum().fillna(0).to_numpy()
        )
    for after in (2, 4, 8):
        added[f"rain_next_{after}"] = (
            track.rain.iloc[::-1]
            .shift()
            .rolling(after, min_periods=1)
            .sum()
            .fillna(0)
            .iloc[::-1]
            .to_numpy()
        )
    daily = track.groupby(level=DAY)
    for col in ("rain", "temp", "solar"):
        for suffix, hours in (
            ("morning", range(6, 11)),
            ("afternoon", range(11, 16)),
            ("evening", range(16, 22)),
        ):
            value = (
                track.loc[track.index.get_level_values(HOUR).isin(hours), col].groupby(level=DAY).mean()
            )
            added[f"{col}_{suffix}"] = out[DAY].map(value).to_numpy()
    added["prev_day_rain"] = out[DAY].map(daily.rain.sum().shift().bfill()).to_numpy()
    out = pd.concat([out, pd.DataFrame(added)], axis=1).set_index(keys)
    tr_keys, te_keys = pd.MultiIndex.from_frame(tr[keys]), pd.MultiIndex.from_frame(test[keys])
    return out.loc[tr_keys], tr[TARGET].to_numpy(), out.loc[te_keys]


def analog_features(reference, targets, query):
    result = np.zeros((len(query), 4))
    for hour in range(24):
        eligible = (reference.index.get_level_values(HOUR) == hour) & reference.open
        selected = query.index.get_level_values(HOUR) == hour
        if not selected.any():
            continue
        known, current = reference.loc[eligible], query.loc[selected]
        date_known, date_current = known.index.get_level_values(DAY), current.index.get_level_values(DAY)
        abs_days = abs(date_current.to_numpy()[:, None] - date_known.to_numpy())
        same_type = current.off.to_numpy()[:, None] == known.off.to_numpy()
        same_weekday = current.dow.to_numpy()[:, None] == known.dow.to_numpy()
        same_holiday = current.holiday.to_numpy()[:, None] == known.holiday.to_numpy()
        restriction = 3.8 * ~same_type + 0.7 * ~same_weekday + 0.4 * ~same_holiday
        distance = restriction + abs_days / 20
        difference = lambda col: abs(current[col].to_numpy()[:, None] - known[col].to_numpy())
        weather = difference("temp") / 8 + difference("temp_day_mean") / 9
        weather += difference("humidity") / 42 + difference("solar") / 1.8
        damp_known = np.log1p(known.rain.to_numpy() + known.rain_previous_4.to_numpy() * 0.30)
        damp_current = np.log1p(current.rain.to_numpy() + current.rain_previous_4.to_numpy() * 0.30)
        damp_distance = abs(damp_current[:, None] - damp_known)
        values = targets[eligible]
        for i, d in enumerate(
            (
                distance + 3.5 * damp_known,
                restriction + abs_days / 8 + 4.5 * damp_known,
                distance + weather + 2.7 * damp_distance,
                restriction + abs_days / 12 + 0.5 * weather + 2.3 * damp_distance,
            )
        ):
            d[abs_days == 0] = np.inf
            k = min(len(values), 20)
            nearest = np.argsort(d, axis=1, kind="stable")[:, :k]
            local = np.take_along_axis(d, nearest, axis=1)
            w = np.exp(-(local - local.min(axis=1, keepdims=True)))
            result[selected, i] = (w * values[nearest]).sum(axis=1) / w.sum(axis=1)
    return pd.DataFrame(
        result, index=query.index, columns=["dry_typical", "dry_near", "weather_typical", "weather_near"]
    )


MODELS = {
    "cat_mae": (5, 930, "MAE", True),
    "cat_deep": (7, 1050, "MAE", True),
    "cat_ratio": (5, 960, "ratio", True),
    "cat_ratio_deep": (7, 1150, "ratio", True),
    "hist_ratio": (6, 620, "ratio", True),
    "cat_weather": (6, 1050, "ratio", False),
}


def forecast_models(x, y, prediction, names=MODELS, fitted_models=None):
    observed = x.open.to_numpy()
    fit_analog = analog_features(x, y, x)
    valid_analog = analog_features(x, y, prediction)
    fitted = x.join(fit_analog).reset_index()
    predicted = prediction.join(valid_analog).reset_index()
    result = {}
    for name in names:
        depth, rounds, loss, use_analogs = MODELS[name]
        features = [c for c in fitted if c != "open" and (use_analogs or c not in fit_analog)]
        if loss == "ratio":
            base = fit_analog.dry_typical.to_numpy() if use_analogs else np.zeros(len(x))
            base_pred = valid_analog.dry_typical.to_numpy() if use_analogs else np.zeros(len(prediction))
            output = np.log((y + OFFSET) / (base + OFFSET))
            weights = np.sqrt(np.clip(y, 50, 1800) / 450)
            loss_function = "RMSE"
        else:
            output, weights, loss_function = y, None, "MAE"
        if name.startswith("hist"):
            model = HistGradientBoostingRegressor(
                loss="absolute_error",
                max_leaf_nodes=31,
                max_depth=depth,
                max_iter=rounds,
                learning_rate=0.055,
                l2_regularization=1,
                early_stopping=False,
                random_state=42,
            )
        else:
            model = CatBoostRegressor(
                iterations=rounds,
                depth=depth,
                learning_rate=0.045,
                loss_function=loss_function,
                verbose=False,
                random_seed=42,
                thread_count=1,
                allow_writing_files=False,
                l2_leaf_reg=6,
                rsm=0.85,
            )
        model.fit(
            fitted.loc[observed, features],
            output[observed],
            sample_weight=weights[observed] if weights is not None else None,
        )
        estimate = model.predict(predicted[features])
        if fitted_models is not None:
            fitted_models[name] = model
        if loss == "ratio":
            estimate = np.exp(estimate) * (base_pred + OFFSET) - OFFSET
        result[name] = np.where(prediction.open, np.maximum(0, estimate), 0)
    return result
