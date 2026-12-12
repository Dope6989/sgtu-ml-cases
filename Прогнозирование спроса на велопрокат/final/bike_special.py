from bike_gam import *


def special_inputs(mode):
    a = h / 24 * 2 * np.pi
    phase = day / 365 * 2 * np.pi
    holiday = w.holiday.to_numpy()
    dow = w.dow.to_numpy()
    ta = w.temp_day_mean.to_numpy()
    vis = w.visibility.to_numpy()
    wind = w.wind.to_numpy()
    envelope = (
        pd.DataFrame(sun.reshape(-1, 24))
        .rolling(31, center=True, min_periods=1)
        .quantile(0.94)
        .to_numpy()
        .ravel()
    )
    cloudy = (envelope - sun) / (envelope + 1.0)
    daydef = np.mean((envelope - sun).reshape(-1, 24), axis=1).repeat(24)
    rush = (np.maximum(0, 1 - np.abs(h - 8) / 2) + np.maximum(0, 1 - np.abs(h - 18) / 2)) * ~off
    smooth = vec(
        np.sin(a),
        np.cos(a),
        np.sin(a * 2) * 0.5,
        np.cos(a * 2) * 0.5,
        (h - 12) / 17,
        np.sin(phase),
        np.cos(phase),
        (day - 180) / 123,
        rbf(day, np.arange(1, 370, 13), 11) * 1.13,
        off * 1.3,
        (w.dow == 5) * 0.64,
        (w.dow == 6) * 0.6,
        (prev & (h <= 7)) * 0.95,
        (post & (h >= 16)) * 0.95,
        (w.dow == 4) * 0.35,
        w.holiday * 0.45,
        (holiday & prev & post) * 0.7,
        (holiday & (prev | post)) * 0.55,
        w.morning_commute * 1.05,
        w.evening_commute,
        rush * 0.63,
        (t - 13) / 13,
        np.maximum(t - 25, 0) / 7,
        np.maximum(5 - t, 0) / 12,
        (ta - 13) / 18,
        (w.temp_day_max - 18) / 20,
        (hum - 60) / 34,
        (vis - 12000) / 16000,
        (wind - 1.6) / 4.3,
        (w.wind.rolling(4, center=True, min_periods=1).mean() - 1.6) / 3.2,
        (w.humidity_day_mean - 60) / 34,
        sun / 3,
        cloudy * 0.9,
        daydef,
        (w.solar_day_mean - 0.55) * 0.55,
        w.snow**0.5 * 0.85,
        (w.snow > 0) * 0.55,
        np.log1p(5 * r) * 0.75,
        (r > 0) * 1.6,
        (lag(r, 1) > 0) * 1.25,
        np.log1p(lag(r, 1) * 5) * 0.58,
        (lag(r, -1) > 0) * 1.2,
        np.log1p(lag(r, -1) * 5) * 0.54,
        (lag(r, 2) > 0) * 0.85,
        (lag(r, -2) > 0) * 0.65,
        np.log1p(w.rain_previous_4) * 0.36,
        np.log1p(w.rain_next_4) * 0.35,
        np.log1p(w.rain_previous_8) * 0.21,
        np.log1p(w.rain_next_8) * 0.23,
        np.maximum(0, hum - 80) / 24,
        (t - lag(t, 24)) / 11,
        (t - lag(t, 72)) / 16,
        (t - lag(t, 168)) / 20,
        hot(h) * 0.73,
    )
    delta = vec(
        (hum - lag(hum, 1)) / 19,
        (lag(hum, -1) - hum) / 19,
        (t - lag(t, 1)) / 3.2,
        (lag(t, -1) - t) / 3.2,
        lag(cloudy, -1),
        lag(cloudy, 1),
        (lag(vis, 1) - 12000) / 15500,
        (lag(vis, -1) - 12000) / 15500,
        np.maximum(0, hum - 90) / 12,
        (hum - lag(hum, 2)) / 32,
        (lag(hum, -2) - hum) / 32,
    )
    wet = (r > 0) | (lag(r, 1) > 0) | (lag(r, -1) > 0)
    gated = delta * (0.18 + 0.82 * wet[:, None])
    if mode == 1:
        return vec(smooth, delta * 0.7, rbf(day, np.arange(1, 370, 6), 4.8) * 0.55)
    if mode == 2:
        return vec(smooth, gated, hot(h + 24 * off) * 0.52, hot(dow) * 0.38)
    return vec(smooth, gated, rbf(day, np.arange(1, 370, 5), 4) * 0.36)


def fit_special(tr, mode, seed):
    offset = [8, 13, 16][mode]
    base = refprofile(tr, offset)
    inputs = special_inputs(mode)
    target = np.log(y + offset) - base
    weights = (np.clip(y, 50, 2200) / 600) ** [0.2, 0.19, 0.28][mode]
    normal = (
        tr & opened & (r == 0) & (w.rain_previous_4.to_numpy() == 0) & (w.rain_next_2.to_numpy() == 0)
    )
    morning = normal & (~off) & (h >= 7) & (h <= 8)
    anomalies = (y < 0.56 * np.exp(base)) & morning & (t >= 11)
    unusual = np.bincount(day, weights=anomalies, minlength=366) >= 2
    weights[unusual[day]] *= 0.06
    params = net(
        inputs,
        target,
        tr & opened,
        weights,
        seed,
        steps=[67, 72, 78][mode],
        delta=[0.094, 0.12, 0.08][mode],
        hidden=(72, 36),
    )
    return dict(params=params, base=base, mode=mode, offset=offset)


def predict_special(bundle):
    p = forward(bundle["params"], special_inputs(bundle["mode"]))[0][:, 0]
    return np.where(opened, np.maximum(0, np.exp(p + bundle["base"]) - bundle["offset"]), 0)
