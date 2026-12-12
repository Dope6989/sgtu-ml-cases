from bike_gam import *
from bike_trees import predict_tree, fit_trees
from bike_special import predict_special, fit_special
from bike_dynamic import dynamic_design, df_fit, neighbors
from bike_rhythm import predict_rhythm, fit_rhythm

options = {}
options["bike_context"] = dict(
    cat_deep=0.07,
    cat_weather=0.10,
    gam2=0.21,
    gam3=0.12,
    nn0=0.04,
    nn1=0.09,
    nn3=0.035,
    spec0=0.335,
    dynamic0=0.0,
)
options["bike_rhythm"] = dict(
    cat_deep=0.045,
    cat_weather=0.065,
    gam2=0.185,
    gam3=0.135,
    nn0=0.0,
    nn1=0.03,
    spec0=0.225,
    spec2=0.15,
    rhythm=0.165,
    dynamic2=0.0,
)
rain_weights = dict(
    cat_deep=0.05,
    cat_weather=0.17,
    gam2=0.19,
    gam3=0.02,
    nn0=0.08,
    nn1=0.0,
    spec0=0.09,
    spec2=0.08,
    rhythm=0.32,
    dynamic2=0.0,
)


def combine(name, values, weights):
    p = sum(values[k] * b for k, b in weights.items())
    if name == "bike_context":
        p *= values["dynamic0"] ** np.where(off, 0.5, 1.05)
    if name == "bike_rhythm":
        assert abs(sum(rain_weights.values()) - 1) < 1e-8
        rainy = sum(values[k] * b for k, b in rain_weights.items())
        p = np.where(w.rain_day_max.to_numpy() > 0, rainy, p)
        p *= 1.003 * values["dynamic2"] ** np.where(off, 0.45, 1.1)
    return np.where(opened, np.maximum(0, p), 0.0)


def estimate(name, model):
    if name == "rhythm":
        return np.mean([predict_rhythm(m) for m in model], axis=0)[~known]
    if name.startswith("cat"):
        return predict_tree(name, model)
    if name.startswith("gam"):
        return predict_gam(model)[~known]
    if name.startswith("nn"):
        return np.mean([predict_net(m) for m in model], axis=0)[~known]
    if name.startswith("spec"):
        return np.mean([predict_special(m) for m in model], axis=0)[~known]
    if name.startswith("dynamic"):
        full = predict_gam(model, dynamic_design(int(name[-1])))
        return neighbors(full, known)[~known]
    raise KeyError(name)


def fit_member(name):
    if name == "rhythm":
        return [fit_rhythm(known, 1033 + j * 153) for j in range(8)]
    mode = int(name[-1])
    if name.startswith("nn"):
        return [fit_net(known, mode, 139 + mode * 400 + j * 47) for j in range(5)]
    if name.startswith("spec"):
        return [fit_special(known, mode, 87 + mode * 400 + j * 73) for j in range(6)]
    with threadpool_limits(2):
        if name.startswith("dynamic"):
            return df_fit(dynamic_design(mode), known, mode)
        if name.startswith("gam"):
            return robust(design(mode), known, mode)
    raise KeyError(name)


def export(name, cache=None):
    weights = options[name]
    assert abs(sum(weights.values()) - 1) < 1e-8
    if cache is None:
        cache = {}
    if any(k.startswith("cat") and k not in cache for k in weights):
        cache.update(fit_trees())
    fitted = {k: cache[k] for k in weights if k in cache}
    for k in weights:
        if k not in fitted:
            fitted[k] = fit_member(k)
    cache.update(fitted)
    joblib.dump({"models": fitted, "weights": weights}, root / (name + ".joblib"), compress=3)
    bundle = joblib.load(root / (name + ".joblib"))
    values = {}
    for key in weights:
        values[key] = np.ones(len(y))
        values[key][~known] = estimate(key, bundle["models"][key])
    forecast = combine(name, values, weights)
    assert (forecast[~opened] == 0).all()
    return submit(name, forecast)
