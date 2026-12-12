from bike_net import *
from scipy.linalg import solve


def vec(*args):
    return np.column_stack(args).astype("float32")


def rbf(v, centers, width):
    return np.exp(-0.5 * ((np.array(v)[:, None] - np.array(centers)) / width) ** 2)


def cross(a, b):
    return (a[:, :, None] * b[:, None, :]).reshape(len(a), -1)


def hot(v):
    return np.eye(np.max(v) + 1)[v]


def design(mode):
    a = h / 24 * 2 * np.pi
    phase = day / 365 * 2 * np.pi
    holiday = w.holiday.to_numpy()
    dow = w.dow.to_numpy()
    work = ~off
    morning = (h >= 6) & (h <= 9)
    rush = (np.maximum(0, 1 - np.abs(h - 8) / 2) + np.maximum(0, 1 - np.abs(h - 18) / 2)) * work
    pre = h <= 5
    daypart = (h >= 10) & (h <= 17)
    evening = h >= 18
    hotday = np.maximum(0, t - 24) / 8
    cold = np.maximum(0, 6 - t) / 15
    dark = np.maximum(0, np.cos((h - 12.8) * np.pi / 12) - 0.26 * np.cos(phase - 0.4))
    cloudy = (3.1 * dark - sun) / 2
    wind = w.wind.to_numpy()
    vis = w.visibility.to_numpy()
    snow = w.snow.to_numpy()
    ta = w.temp_day_mean.to_numpy()
    temp = vec(
        (t - 14) / 15,
        cold,
        hotday,
        rbf(t, [-8, 2, 12, 22, 32], 7),
        (ta - 14) / 15,
        np.maximum(0, ta - 23) / 8,
        np.maximum(0, 6 - ta) / 15,
    )
    time = vec(
        np.sin(a),
        np.cos(a),
        np.sin(a * 2) * 0.7,
        np.cos(a * 2) * 0.7,
        rush,
        off * 0.85,
        pre * 0.5,
        daypart * 0.5,
        morning * 0.5,
        evening * 0.5,
    )
    seasonal = vec(
        np.cos(phase),
        np.sin(phase),
        np.cos(phase * 2) * 0.6,
        np.sin(phase * 2) * 0.6,
        (day - 185) / 180,
        rbf(day, np.arange(1, 370, 32), 24),
    )
    short = rbf(day, np.arange(1, 370, 9), 9)
    veryshort = rbf(day, np.arange(1, 370, 4), 3.7)
    mh = hot(h)
    wd = hot(h + 24 * off)
    humidity = (hum - 60) / 30
    changes = vec(
        (t - lag(t, 1)) / 3,
        (lag(t, -1) - t) / 3,
        (hum - lag(hum, 1)) / 15,
        (lag(hum, -1) - hum) / 15,
        (lag(hum, -2) - hum) / 22,
        (hum - lag(hum, 2)) / 22,
        (t - lag(t, 24)) / 6,
        (t - lag(t, 72)) / 9,
        (hum - lag(hum, 24)) / 30,
        (wind - 1.6) / 2,
        (w.wind.rolling(5, center=True, min_periods=1).mean() - 1.6) / 1.5,
        (vis - 12000) / 10000,
        (lag(vis, 1) - 12000) / 10000,
        humidity,
        np.maximum(0, hum - 80) / 13,
        np.maximum(0, hum - 90) / 8,
        (w.humidity_day_mean - 60) / 24,
        (w.humidity_day_max - 80) / 20,
        cloudy,
        lag(cloudy, 1),
        lag(cloudy, -1),
        w.solar_day_mean - 0.55,
        w.solar_day_max - 1.8,
        w.solar_morning - 0.55,
        w.solar_evening - 0.55,
        (t - ta) / 5,
        (w.temp_day_max - ta - 5) / 4,
        np.maximum(0, wind - 3) / 2,
    )
    wet = vec(
        *[
            vec(lag(r, k) > 0, np.log1p(3 * lag(r, k)) * 0.52, np.clip(lag(r, k), 0, 1) * 0.7) * weight
            for k, weight in zip([0, 1, -1, 2, -2, 3, -3], [1, 0.85, 0.67, 0.39, 0.33, 0.28, 0.22])
        ]
    )
    longer = vec(
        *[
            vec(np.log1p(v) * 0.36, v > 0) * wgt
            for v, wgt in [
                (w.rain_previous_4, 1),
                (w.rain_next_4, 1),
                (w.rain_previous_8, 1),
                (w.rain_next_8, 1),
                (w.rain_previous_24, 0.55),
                (w.rain_morning, 0.65),
                (w.rain_evening, 0.65),
            ]
        ]
    )
    wet2 = vec(
        r > 0,
        lag(r, 1) > 0,
        lag(r, -1) > 0,
        np.log1p(3 * r) * 0.52,
        np.log1p(3 * lag(r, 1)) * 0.4,
        np.log1p(3 * lag(r, -1)) * 0.35,
        (w.rain_previous_4 > 0) * 0.6,
        (w.rain_next_4 > 0) * 0.6,
    )
    wetcondition = vec(
        (t - 14) / 17,
        humidity,
        np.maximum(0, hum - 80) / 13,
        (vis - 12000) / 14000,
        (hum - lag(hum, 1)) / 18,
        (lag(hum, -1) - hum) / 18,
        (t - lag(t, 1)) / 3,
        (lag(t, -1) - t) / 3,
        np.maximum(0, 2 - t) / 10,
        cloudy,
        lag(cloudy, 1),
        lag(cloudy, -1),
    )
    snowfeat = vec(snow > 0, np.sqrt(snow), snow > lag(snow, 1), np.maximum(snow - lag(snow, 1), 0))
    calendar = vec(
        hot(dow),
        prev,
        post,
        (dow == 5) & ~holiday,
        (dow == 6) & ~holiday,
        holiday,
        holiday & (prev | post),
        holiday & prev & post,
    )
    weekend = vec(pre, morning, daypart, evening, np.sin(a), np.cos(a), np.sin(2 * a), np.cos(2 * a))
    strength = [1, 1.8, 0.65, 1.15][mode]
    blocks = [
        vec(
            np.ones(len(t)) * 4,
            wd * 2.5,
            mh,
            seasonal * 1.6,
            short * 0.73,
            veryshort * 0.28,
            temp * 0.74,
            changes * 0.17,
            calendar * 0.35,
            wet * 1.8,
            wet2 * 1.35,
            longer * 0.32,
            snowfeat * 0.55,
        ),
        cross(time, seasonal) * 0.27,
        cross(time, short) * 0.115 * strength,
        cross(wd, seasonal) * 0.16,
        cross(mh, seasonal) * 0.19,
        cross(time, temp) * 0.20,
        cross(wd, temp[:, :3]) * 0.20,
        cross(mh, temp[:, :3]) * 0.19,
        cross(weekend, calendar) * 0.27,
        cross(mh, calendar) * 0.11,
        cross(temp[:, :3], calendar) * 0.086,
        cross(off[:, None], temp) * 0.26,
        cross(time, changes) * 0.052 * strength,
        cross(temp[:, :3], changes) * 0.060,
        cross(wet2, wet2) * 0.46,
        cross(wet2, wetcondition) * 0.33,
        cross(wet2, time) * 0.2,
        cross(time, snowfeat) * 0.14,
        cross(wet2, snowfeat) * 0.19,
        cross(temp[:, :3], seasonal) * 0.16,
        cross(holiday[:, None], vec(prev, post)) * 0.5,
    ]
    if mode == 3:
        blocks.extend(
            [
                cross(wet2, changes) * 0.12,
                cross(wet2, longer) * 0.13,
                cross(weekend, short) * 0.15,
                cross(weekend, veryshort) * 0.09,
                cross(holiday[:, None], weekend) * 0.18,
            ]
        )
    return np.ascontiguousarray(vec(*blocks))


def robust(inputs, tr, mode):
    offset = [8, 18, 5, 12][mode]
    mask = tr & opened
    x = inputs[mask]
    v = np.log(y[mask] + offset)
    weights0 = np.clip((y[mask] + 90) / 690, 0.14, 3) ** [0.16, 0.22, 0.07, 0.27][mode]
    weights = weights0.copy()
    for k in range(7):
        xw = x * weights.astype("float32")[:, None]
        gram = (xw.T @ x).astype(float)
        gram.flat[:: gram.shape[0] + 1] += 1.0
        coeff = solve(gram, xw.T @ v, assume_a="pos", check_finite=False)
        err = x @ coeff - v
        scale = 0.085 + 18 / (y[mask] + 130)
        weights = weights0 / np.sqrt(1 + (err / scale) ** 2)
    return coeff, offset, mode


def predict_gam(model, inputs=None):
    coeff, offset, mode = model
    if inputs is None:
        inputs = design(mode)
    return np.where(opened, np.maximum(0, np.exp(inputs @ coeff) - offset), 0)
