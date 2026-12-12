"""Use the two trees and the neural nets of bike_rhythm on the requested hours."""
import hashlib
import joblib
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits


def load_bundle(folder):
    model_path = folder / 'model.joblib'
    bundle = joblib.load(model_path)
    calendar = joblib.load(folder / 'calendar.joblib')
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != calendar['sha256']:
        raise RuntimeError("Rebuild calendar.joblib for this model with export_calendar.py")
    bundle.update(calendar)
    bundle['name'] = "bike_rhythm"
    return bundle


def neural_forecast(net, x, positions):
    w1, b1, w2, b2, w3, b3 = net['params']
    first = x @ w1 + b1
    second = (first * expit(first)) @ w2 + b2
    correction = ((second * expit(second)) @ w3 + b3)[:, 0]
    return np.maximum(0, np.exp(correction + net['base'][positions]) - net['offset'])


def predict_rentals(bundle, rows):
    positions = bundle['calendar'].index.get_indexer(rows.index)
    if (positions < 0).any():
        raise ValueError("Day or hour outside the model calendar")
    data = rows.reset_index()
    members = bundle['models']
    wet = data.rain_day_max.to_numpy() > 0
    values = np.zeros(len(rows))
    with threadpool_limits(limits=1):
        for key, weight in bundle['weights'].items():
            if key == 'dynamic2':
                continue  # Applied as a multiplicative adjustment below.
            weights = np.where(wet, bundle['rain_weights'][key], weight)
            if not np.any(weights):
                continue
            if key.startswith('cat_'):
                tree = members[key]
                p = tree.predict(data[tree.feature_names_], thread_count=1)
                if key == 'cat_weather':
                    p = (np.exp(p) - 1) * 35.
            elif key.startswith('gam'):
                p = data[key].to_numpy()
            else:
                x = bundle['inputs'][key][positions]
                p = np.mean([neural_forecast(net, x, positions) for net in members[key]], axis=0)
            values += weights * np.maximum(0, p)
    return np.where(data.open, values * (1.003 * data.boundary.to_numpy()), 0.)
