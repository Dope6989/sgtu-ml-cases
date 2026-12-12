from bike_gam import *


def dynamic_design(mode):
    a = h / 24 * 2 * np.pi
    phase = day / 365 * 2 * np.pi
    holiday = w.holiday.to_numpy()
    dow = w.dow.to_numpy()
    rush = (np.maximum(0, 1 - np.abs(h - 8) / 2) + np.maximum(0, 1 - np.abs(h - 18) / 2)) * ~off
    clock = vec(np.sin(a), np.cos(a), np.sin(2 * a) * 0.75, np.cos(2 * a) * 0.75, rush, off)
    seasons = vec(np.sin(phase), np.cos(phase), (day - 180) / 165, rbf(day, np.arange(1, 370, 23), 19))
    hotday = np.maximum(0, t - 24) / 10
    rh = (hum - 60) / 30
    vis = w.visibility.to_numpy()
    wind = w.wind.to_numpy()
    ta = w.temp_day_mean.to_numpy()
    envelope = (
        pd.DataFrame(sun.reshape(-1, 24))
        .rolling(31, center=True, min_periods=1)
        .quantile(0.94)
        .to_numpy()
        .ravel()
    )
    cloudy = (envelope - sun) / (envelope + 1.0)
    daydef = np.mean((envelope - sun).reshape(-1, 24), axis=1).repeat(24)
    wet = vec(
        (r > 0),
        lag(r, 1) > 0,
        lag(r, -1) > 0,
        np.log1p(5 * r) * 0.52,
        np.log1p(5 * lag(r, 1)) * 0.42,
        np.log1p(5 * lag(r, -1)) * 0.35,
    )
    dewpoint = w.dew.to_numpy()
    discomfort = 0.65 * t + 0.35 * dewpoint
    dev = vec(
        (t - lag(t, 1)) / 3,
        (lag(t, -1) - t) / 3,
        (hum - lag(hum, 1)) / 16,
        (lag(hum, -1) - hum) / 16,
        (lag(vis, 1) - 12000) / 14000,
        (lag(vis, -1) - 12000) / 14000,
        (hum - lag(hum, 3)) / 24,
        (wind - 1.6) / 2,
        (lag(wind, 1) - 1.6) / 2,
        (lag(wind, -1) - 1.6) / 2,
        daydef,
        (lag(t, 1) - lag(t, 2)) / 3,
        (lag(t, -2) - lag(t, -1)) / 3,
        (lag(hum, 1) - lag(hum, 2)) / 17,
        (lag(hum, -2) - lag(hum, -1)) / 17,
        np.maximum(0, hum - 88) / 8,
        np.maximum(0, lag(hum, -1) - 88) / 8,
        np.maximum(0, lag(hum, 1) - 88) / 8,
        np.sqrt(np.clip(1.0 - vis / 5000, 0, 1)),
        (lag(r, 2) > 0),
        (lag(r, -2) > 0),
        np.sqrt(lag(r, 2)) * 0.4,
        np.sqrt(lag(r, -2)) * 0.4,
        cloudy,
        lag(cloudy, -1),
        lag(cloudy, 1),
    )
    smooth = vec(
        np.maximum(0, discomfort - 22) / 7,
        np.maximum(0, discomfort - 28) / 6,
        (ta - lag(ta, 24)) / 6,
        (t - lag(t, 48)) / 8,
        (hum - lag(hum, 24)) / 31,
        (hum - lag(hum, 48)) / 31,
        (t - lag(t, 168)) / 11,
        (ta - lag(ta, 168)) / 9,
        (ta - lag(ta, -24)) / 7,
        cloudy,
        daydef,
        (t - lag(t, 6)) / 8,
        hotday,
        (t - 12) / 12,
        np.maximum(0, t - 30) / 7,
        rh,
        np.clip((hum - 65) / 24, 0, 1),
    )
    time = vec(np.sin(a), np.cos(a), rush, off, ((h >= 6) & (h <= 9)), (h >= 18))
    strength = [1.0, 0.55, 1.3, 1.0][mode]
    blocks = [
        design(0),
        smooth * 0.12,
        dev * 0.095,
        cross(clock, smooth) * 0.065 * strength,
        cross(wet, dev) * 0.19,
        cross(wet, wet) * 0.27,
        cross(vec((t - 14) / 15, hotday, (ta - 14) / 16), seasons) * 0.11,
        cross(time, rbf(day, np.arange(2, 370, 5), 4)) * strength * 0.095,
        cross(hot(h), vec(hotday, rh, daydef, (t - 14) / 15, (ta - 14) / 16)) * 0.068,
        cross(
            time,
            vec(
                (dow == 5) & ~holiday,
                (dow == 6) & ~holiday,
                holiday & prev,
                holiday & post,
                prev & ~off,
                post & ~off,
            ),
        )
        * strength
        * 0.21,
    ]
    return np.ascontiguousarray(vec(*blocks))


def df_fit(inputs, tr, mode):
    offset = [8, 10, 9, 16][mode]
    alpha = [0.28, 0.14, 0.56, 0.65][mode]
    power = [0.14, 0.06, 0.24, 0.05][mode]
    mask = tr & opened
    x = inputs[mask]
    v = np.log(y[mask] + offset)
    weights0 = np.clip((y[mask] + 90) / 690, 0.14, 3) ** power
    weights = weights0.copy()
    unsteady = (r > 0) | (w.rain_previous_4.to_numpy() > 0) | (w.rain_next_4.to_numpy() > 0)
    scale = (0.078 + 15 / (y[mask] + 150)) * (1 + 0.7 * unsteady[mask])
    for k in range(6):
        xw = x * weights.astype("float32")[:, None]
        gram = (xw.T @ x).astype(float)
        gram.flat[:: gram.shape[0] + 1] += alpha
        coeff = solve(gram, xw.T @ v, assume_a="pos", check_finite=False)
        err = x @ coeff - v
        weights = weights0 / np.sqrt(1 + (err / scale) ** 2)
        if k >= 1 and mode != 3:
            extremes = (~unsteady[mask]) & (h[mask] >= 6) & (h[mask] <= 9) & ~off[mask] & (err > 0.52)
            unusual = np.bincount(day[mask], weights=extremes, minlength=366) >= 2
            weights[unusual[day[mask]]] *= 0.055
    return coeff, offset, mode


def neighbors(pred, tr):
    z = np.where(tr & opened, np.clip(np.log((y + 50) / (pred + 50)), -0.24, 0.24), 0.0)
    damp = (r > 0) | (lag(r, 1) > 0) | (lag(r, -1) > 0)
    z = np.where(damp, z * 0.18, z)
    u = z.reshape(365, 24)
    left = lag((u[:, -3:] @ [0.15, 0.25, 0.6]).repeat(24), 24)
    right = lag((u[:, :3] @ [0.6, 0.25, 0.15]).repeat(24), -24)
    return np.exp(left * 0.68 * np.exp(-h / 3.0) + right * 0.63 * np.exp(-(23 - h) / 3.2))
