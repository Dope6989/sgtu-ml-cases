"""Выбор альтернативы v7 по локальной повторной кросс-валидации."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits

from models import BASELINE, BASE_THRESHOLD, BLENDS, FEATURES, candidates

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
TARGET = "job_at_risk"
SELECTION = (42, 137)
CONFIRMATION = (263, 509, 877)


def read_data():
    train, test, template = (pd.read_csv(PROJECT / "data" / name) for name in
                             ("train.csv", "test.csv", "sample_submission.csv"))
    assert set(train) == {"id", TARGET, *FEATURES} and set(test) == {"id", *FEATURES}
    assert list(template) == ["id", TARGET] and test.id.is_unique and template.id.is_unique
    assert set(test.id) == set(template.id) and not set(train.id) & set(test.id)
    return train, test, template


def macro_f1(y, p, threshold):
    return float(f1_score(y, p >= threshold, average="macro", zero_division=0))


def choose_threshold(y, p):
    truth = np.asarray(y, dtype=bool)
    grid = np.arange(60, 141) / 200
    labels = p[:, None] >= grid
    tp, fp = labels[truth].sum(axis=0), labels[~truth].sum(axis=0)
    fn, tn = truth.sum() - tp, (~truth).sum() - fp
    f1 = tp / (2 * tp + fp + fn) + tn / (2 * tn + fp + fn)
    best = np.flatnonzero(np.isclose(f1, f1.max(), atol=1e-12, rtol=0))
    return float(grid[min(best, key=lambda i: abs(grid[i] - .5))])


def predict(model, x):
    return model.predict_proba(x)[:, 1]


def add_blends(scores):
    return {
        name: sum(weight * scores[part] for part, weight in weights.items())
        for name, weights in BLENDS.items()
    }


def oof(x, y, seed, factories):
    split = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(x, y))
    scores = {}
    for name, factory in factories.items():
        p = np.empty(len(y))
        for fit, valid in split:
            estimator = factory().fit(x.iloc[fit], y.iloc[fit])
            p[valid] = predict(estimator, x.iloc[valid])
        scores[name] = p
    return scores | add_blends(scores)


def paired_interval(y, old, new, threshold):
    rng = np.random.default_rng(42)
    values = []
    actual = np.asarray(y)
    for _ in range(800):
        idx = rng.integers(0, len(y), size=len(y))
        values.append(macro_f1(actual[idx], new[idx], threshold)
                      - macro_f1(actual[idx], old[idx], BASE_THRESHOLD))
    return np.quantile(values, [.025, .975]).tolist()


def make_submission(test, template, models, weights, threshold):
    score = sum(weight * predict(models[name], test[FEATURES]) for name, weight in weights.items())
    assert np.isfinite(score).all()
    labels = pd.Series((score >= threshold).astype(int), index=test.id)
    result = template.assign(job_at_risk=template.id.map(labels))
    assert result.id.equals(template.id) and result[TARGET].isin([0, 1]).all()
    return result


def main():
    train, test, template = read_data()
    x, y = train[FEATURES], train[TARGET]
    x_dev, x_holdout, y_dev, y_holdout = train_test_split(x, y, test_size=.2, stratify=y, random_state=42)
    factories = candidates()
    rounds = {}
    for seed in (*SELECTION, *CONFIRMATION):
        rounds[seed] = oof(x_dev, y_dev, seed, factories)
        print(f"Готово разбиение {seed}", flush=True)

    scores, thresholds = {}, {}
    for name in (*factories, *BLENDS):
        threshold = BASE_THRESHOLD
        if name != BASELINE:
            probability = np.concatenate([rounds[seed][name] for seed in SELECTION])
            threshold = choose_threshold(np.tile(y_dev.to_numpy(), len(SELECTION)), probability)
        thresholds[name] = threshold
        scores[name] = {seed: macro_f1(y_dev, rounds[seed][name], threshold) for seed in rounds}

    def selection_average(name):
        return np.mean([scores[name][seed] for seed in SELECTION])

    chosen = max((name for name in scores if name != BASELINE), key=selection_average)
    fitted_dev = {name: factory().fit(x_dev, y_dev) for name, factory in factories.items()}
    holdout = {name: predict(model, x_holdout) for name, model in fitted_dev.items()}
    holdout |= add_blends(holdout)
    local = {name: {"macro_f1": macro_f1(y_holdout, p, thresholds[name]),
                    "average_precision": float(average_precision_score(y_holdout, p))}
             for name, p in holdout.items()}
    deltas = [scores[chosen][seed] - scores[BASELINE][seed] for seed in CONFIRMATION]
    interval = paired_interval(y_holdout, holdout[BASELINE], holdout[chosen], thresholds[chosen])
    accepted = bool(np.mean(deltas) > .003 and sum(delta > 0 for delta in deltas) >= 2
                    and local[chosen]["macro_f1"] >= local[BASELINE]["macro_f1"])

    weights = BLENDS.get(chosen, {chosen: 1.})
    final = {name: factories[name]().fit(x, y) for name in weights}
    submission = make_submission(test, template, final, weights, thresholds[chosen])
    previous_model = factories[BASELINE]().fit(x, y)
    previous = make_submission(test, template, {BASELINE: previous_model}, {BASELINE: 1.}, BASE_THRESHOLD)
    previous_csv = ROOT.parent / "experiments/new-methods/submission_new_jobs.csv"
    if previous_csv.is_file():
        assert_frame_equal(previous, pd.read_csv(previous_csv))

    result = {
        "baseline": BASELINE,
        "candidate": chosen,
        "selection_seeds": SELECTION,
        "confirmation_seeds": CONFIRMATION,
        "rows_dev": len(x_dev),
        "rows_holdout": len(x_holdout),
        "folds": scores,
        "thresholds": thresholds,
        "holdout": local,
        "candidate_confirmation_deltas": deltas,
        "holdout_delta_interval": interval,
        "candidate_accepted": accepted,
        "submission_rows": len(submission),
        "different_from_previous": int(submission[TARGET].ne(previous[TARGET]).sum()),
        "group_balance": train.groupby("f49")[TARGET].agg(["size", "mean"]).to_dict(),
    }
    submission.to_csv(ROOT / "submission_refined_jobs.csv", index=False, encoding="utf-8")
    assert_frame_equal(submission, pd.read_csv(ROOT / "submission_refined_jobs.csv"))
    joblib.dump({"model": chosen, "models": final, "weights": weights, "threshold": thresholds[chosen]},
                ROOT / "model.joblib", compress=3)
    (ROOT / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        main()
