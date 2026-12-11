"""Вложенное сравнение версии 7, поправок RIASEC и стекинга."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from models import BASELINE, BASE_THRESHOLD, FEATURES, candidates, pd_codes
from run import TARGET, choose_threshold, macro_f1, predict, read_data

ROOT = Path(__file__).resolve().parent
PARTIAL = "Логистическая модель с частичным объединением групп"
PLS = "PLS с частичным объединением групп"
BLEND = "Фиксированная смесь GP и логистической модели"
CALIBRATED = "Калибровка GP по RIASEC"
STACK = "Стекинг GP, логистической модели и PLS"
BASE_MODELS = (BASELINE, PARTIAL, PLS)
METHODS = (*BASE_MODELS, BLEND, CALIBRATED, STACK)
META_FEATURES = {CALIBRATED: (BASELINE,), STACK: BASE_MODELS}
OUTER_SEEDS = (73, 307, 619)


def strata(x, y):
    return x.f49.fillna(0).astype(int).astype(str).to_numpy() + ":" + y.astype(str).to_numpy()


def meta_design(x, probability, names):
    scores = np.column_stack([logit(np.clip(probability[name], .0001, .9999)) for name in names])
    interests = np.eye(7)[pd_codes(x.f49.fillna(0).to_numpy())]
    return np.column_stack((scores, interests * .55))


def logistic_meta(features, target):
    return LogisticRegression(C=.3, max_iter=1600, random_state=42).fit(features, target)


def fit_outer(x, y, prediction_x, seed):
    factories = candidates()
    groups = strata(x, y)
    inner = list(StratifiedKFold(n_splits=4, shuffle=True, random_state=seed).split(x, groups))
    inner_scores, prediction, models = {}, {}, {}
    for name in BASE_MODELS:
        p = np.empty(len(y))
        for fit, valid in inner:
            fitted = factories[name]().fit(x.iloc[fit], y.iloc[fit])
            p[valid] = predict(fitted, x.iloc[valid])
        inner_scores[name] = p
        models[name] = factories[name]().fit(x, y)
        prediction[name] = predict(models[name], prediction_x)

    inner_scores[BLEND] = .55 * inner_scores[BASELINE] + .45 * inner_scores[PARTIAL]
    prediction[BLEND] = .55 * prediction[BASELINE] + .45 * prediction[PARTIAL]
    for name, components in META_FEATURES.items():
        meta_x = meta_design(x, inner_scores, components)
        meta_prediction = meta_design(prediction_x, prediction, components)
        meta_oof = np.empty(len(y))
        for fit, valid in inner:
            meta = logistic_meta(meta_x[fit], y.iloc[fit])
            meta_oof[valid] = predict(meta, meta_x[valid])
        inner_scores[name] = meta_oof
        models[name] = logistic_meta(meta_x, y)
        prediction[name] = predict(models[name], meta_prediction)

    thresholds = {name: choose_threshold(y, inner_scores[name]) for name in METHODS if name != BASELINE}
    thresholds[BASELINE] = BASE_THRESHOLD
    return prediction, thresholds, models


def evaluate_round(x, y, seed):
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    predictions = {name: np.empty(len(y), dtype=bool) for name in METHODS}
    thresholds = {name: [] for name in METHODS}
    for fold, (fit, valid) in enumerate(outer.split(x, strata(x, y))):
        probability, cutoff, _ = fit_outer(x.iloc[fit], y.iloc[fit], x.iloc[valid], seed + fold)
        for name in METHODS:
            predictions[name][valid] = probability[name] >= cutoff[name]
            thresholds[name].append(cutoff[name])
    return predictions, thresholds


def main():
    train, test, template = read_data()
    x, y = train[FEATURES], train[TARGET]
    x_test = test[FEATURES]
    scores, rounds, thresholds = {}, {}, {}
    for seed in OUTER_SEEDS:
        rounds[seed], thresholds[seed] = evaluate_round(x, y, seed)
        scores[seed] = {name: macro_f1(y, p, .5) for name, p in rounds[seed].items()}
        print(f"Вложенная проверка {seed}: {scores[seed]}", flush=True)

    means = {name: float(np.mean([scores[seed][name] for seed in OUTER_SEEDS])) for name in METHODS}
    chosen = max((name for name in METHODS if name != BASELINE), key=means.get)
    paired = [scores[seed][chosen] - scores[seed][BASELINE] for seed in OUTER_SEEDS]
    accepted = bool(np.mean(paired) >= .003 and min(paired) >= 0)
    candidate_prob, candidate_cut, models = fit_outer(x, y, x_test, 42)
    new = pd.Series((candidate_prob[chosen] >= candidate_cut[chosen]).astype(int), index=test.id)
    previous = pd.Series((candidate_prob[BASELINE] >= BASE_THRESHOLD).astype(int), index=test.id)
    submission = template.assign(job_at_risk=template.id.map(new))
    assert submission.id.equals(template.id) and submission[TARGET].isin((0, 1)).all()
    result = {
        "baseline": BASELINE,
        "candidate": chosen,
        "rounds": scores,
        "means": means,
        "thresholds_by_fold": thresholds,
        "candidate_threshold": candidate_cut[chosen],
        "rows": len(train),
        "test_rows": len(test),
        "candidate_round_deltas": paired,
        "candidate_accepted": accepted,
        "different_from_previous": int(new.ne(previous).sum()),
    }
    output = ROOT / "submission_nested_jobs.csv"
    submission.to_csv(output, index=False, encoding="utf-8")
    assert_frame_equal(submission, pd.read_csv(output))
    joblib.dump({"model": chosen, "models": models, "threshold": candidate_cut[chosen]},
                ROOT / "model_nested.joblib", compress=3)
    (ROOT / "metrics_nested.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        main()
