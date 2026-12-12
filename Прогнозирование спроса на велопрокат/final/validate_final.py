"""Rebuild the reported development metrics. No test labels are used."""

from reproduce import root, default, threadpool_limits, np, pd


def bike_cv():
    import bike_final as b

    weights = b.options[default]
    values = {k: np.ones(len(b.y)) for k in weights}
    for i, tr, va in b.folds():
        if i == 6:
            break
        print("Fold", i + 1, flush=True)
        cats = b.b.forecast_models(
            b.weather.loc[tr], b.y[tr], b.weather.loc[va], names=["cat_deep", "cat_weather"]
        )
        for key in weights:
            if key in cats:
                values[key][va] = cats[key]
            elif key.startswith("nn"):
                mode = int(key[-1])
                values[key][va] = np.mean(
                    [b.predict_net(b.fit_net(tr, mode, 139 + mode * 400 + j * 47))[va] for j in range(5)],
                    axis=0,
                )
            elif key.startswith("spec"):
                mode = int(key[-1])
                values[key][va] = np.mean(
                    [
                        b.predict_special(b.fit_special(tr, mode, 87 + mode * 400 + j * 73))[va]
                        for j in range(6)
                    ],
                    axis=0,
                )
            elif key == "rhythm":
                values[key][va] = np.mean(
                    [b.predict_rhythm(b.fit_rhythm(tr, 1033 + j * 153))[va] for j in range(8)], axis=0
                )
            elif key.startswith("gam"):
                mode = int(key[-1])
                with threadpool_limits(2):
                    u = b.design(mode)
                    model = b.robust(u, tr, mode)
                    values[key][va] = b.predict_gam(model, u)[va]
            elif key.startswith("dynamic"):
                mode = int(key[-1])
                with threadpool_limits(2):
                    u = b.dynamic_design(mode)
                    model = b.df_fit(u, tr, mode)
                    values[key][va] = b.neighbors(b.predict_gam(model, u), tr)[va]
            else:
                raise KeyError(key)
    return bike_report(
        b, b.combine(default, values, weights), 0.5 * (values["cat_deep"] + values["cat_weather"])
    )


def bike_report(b, p, baseline):
    results = []
    segments = [("all", b.known)] + [("fold_" + str(i + 1), va) for i, tr, va in b.folds() if i != 6]
    segments.extend(
        [
            ("rainy_day", b.weather.rain_day_max.to_numpy() > 0),
            ("dry_day", b.weather.rain_day_max.to_numpy() == 0),
            ("rush_hour", np.isin(b.h, [7, 8, 17, 18, 19]) & ~b.off),
            ("day_off", b.off),
        ]
    )
    for group, f in segments:
        m = b.known & f
        results.append(
            dict(
                group=group,
                hours=m.sum(),
                baseline_mae=np.mean(np.abs(baseline[m] - b.y[m])),
                final_mae=np.mean(np.abs(p[m] - b.y[m])),
            )
        )
    return pd.DataFrame(results)


if __name__ == "__main__":
    with threadpool_limits(1):
        table = bike_cv()
    print(table.to_string(index=False))
    table.to_csv(root / "validation_rebuilt.csv", index=False)
