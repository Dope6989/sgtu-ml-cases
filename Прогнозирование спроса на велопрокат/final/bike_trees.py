from calendar_data import *
import joblib
from threadpoolctl import threadpool_limits


def fit_trees():
    models = {}
    b.forecast_models(
        weather.loc[known],
        y[known],
        weather.loc[~known],
        names=["cat_deep", "cat_weather"],
        fitted_models=models,
    )
    return models


def predict_tree(name, model, calendar=None):
    a = weather.loc[known]
    query = weather.loc[~known]
    # Equal-distance neighbours can be ordered differently by np.argpartition.
    # Replay the original calendar features only for a saved contest model.
    if calendar is None:
        analogs = b.analog_features(a, y[known], query)
    else:
        columns = ["dry_typical", "dry_near", "weather_typical", "weather_near"]
        pd.testing.assert_frame_equal(
            query, calendar.loc[query.index, query.columns], check_exact=False, rtol=1e-7, atol=1e-8
        )
        analogs = calendar.loc[query.index, columns]
    all_x = query.join(analogs).reset_index()
    pred = model.predict(all_x[model.feature_names_], thread_count=1)
    if name == "cat_weather":
        pred = (np.exp(pred) - 1) * b.OFFSET
    return np.where(opened[~known], np.maximum(0, pred), 0.0)
