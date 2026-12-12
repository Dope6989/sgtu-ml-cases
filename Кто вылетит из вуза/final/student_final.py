from students import *


def blend(*pairs):
    a = {}
    for weight, name in pairs:
        for key, val in ({name: 1} if isinstance(name, str) else name).items():
            a[key] = a.get(key, 0.0) + weight * val
    assert abs(sum(a.values()) - 1) < 1e-8
    return a


slim = blend((0.55, "log_brier"), (0.30, "log_logit"), (0.15, "prior_brier"))
options = {
    "submission_mlp": ({"mlp42": 1.0}, 0.425),
    "student_blend": (blend((0.50, "mlp42"), (0.50, slim)), 0.425),
}


def infer(bundle, x):
    prob = sum(weight * predict(model, x) for weight, model in bundle["members"])
    return prob, (prob >= bundle["threshold"]).astype(int)


def write(name):
    weights, t = options[name]
    fitted = [(weight, fit_one(key, X, y)) for key, weight in weights.items()]
    model = {"members": fitted, "threshold": t, "features": list(X), "weights": weights}
    joblib.dump(model, root / (name + ".joblib"), compress=3)
    prob, preds = infer(joblib.load(root / (name + ".joblib")), T)
    q = sample.copy()
    q["dropout"] = q.id.map(pd.Series(preds, index=test.id))
    assert q.id.is_unique and q.dropout.isin([0, 1]).all() and len(q) == len(T)
    q.to_csv(root / (name + ".csv"), index=False)
    return q
