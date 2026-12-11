"""Повторяем отложенную выборку первого решения и сравниваем новые семейства."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits

from features import CATEGORICAL_FEATURES, FEATURES, ID, TARGET
from train import choose_threshold, evaluate, load_data
from round3_models import BASELINE, BASELINE_THRESHOLD, BLEND_WEIGHTS, SEEDS, candidates

ROOT = Path(__file__).resolve().parent
BLEND = "Ансамбль трёх подходов"


def paired_bootstrap(y, baseline, candidate, base_threshold, threshold):
    generator = np.random.default_rng(42)
    differences = []
    actual = np.asarray(y)
    old = baseline >= base_threshold
    new = candidate >= threshold
    for _ in range(600):
        rows = generator.integers(0, len(actual), size=len(actual))
        new_score = f1_score(actual[rows], new[rows], average="macro")
        old_score = f1_score(actual[rows], old[rows], average="macro")
        differences.append(new_score - old_score)
    return np.quantile(differences, [.025, .975]).tolist()


def oof_predictions(factory, x, y, folds):
    p = np.zeros(len(y))
    for fit, valid in folds:
        estimator = factory().fit(x.iloc[fit], y.iloc[fit])
        p[valid] = estimator.predict_proba(x.iloc[valid])[:, 1]
    return p


def blend(scores, weights):
    return sum(weight * scores[name] for name, weight in weights.items())


def make_submission(test, template, models, weights, threshold):
    probabilities = blend({name: model.predict_proba(test[FEATURES])[:, 1]
                           for name, model in models.items()}, weights)
    if not np.isfinite(probabilities).all():
        raise ValueError("Все прогнозы должны быть конечными числами.")
    prediction = pd.Series((probabilities >= threshold).astype(int), index=test[ID])
    submission = template.assign(**{TARGET: template[ID].map(prediction)})
    if submission[TARGET].isna().any() or not submission[ID].equals(template[ID]):
        raise ValueError("Проверьте соответствие тестовых id и шаблона.")
    return submission


def run():
    train, test, template = load_data(ROOT / "data")
    x, y = train[FEATURES], train[TARGET]
    x_dev, x_holdout, y_dev, y_holdout = train_test_split(x, y, test_size=.2, stratify=y, random_state=42)
    factories = candidates()
    repeated = {}
    for seed in SEEDS:
        folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(x_dev, y_dev))
        scores = {}
        for name, factory in factories.items():
            scores[name] = oof_predictions(factory, x_dev, y_dev, folds)
            score = evaluate(y_dev, scores[name], BASELINE_THRESHOLD)
            print(f"{seed} · {name} · Macro-F1 @{BASELINE_THRESHOLD} {score['macro_f1']:.5f}", flush=True)
        scores[BLEND] = blend(scores, BLEND_WEIGHTS)
        repeated[seed] = scores

    cv, thresholds = {}, {}
    for name in (*factories, BLEND):
        combined = np.concatenate([r[name] for r in repeated.values()])
        threshold = BASELINE_THRESHOLD if name == BASELINE else choose_threshold(
            np.tile(y_dev.to_numpy(), len(SEEDS)), combined
        )
        thresholds[name] = threshold
        cv[name] = [evaluate(y_dev, round_[name], threshold)["macro_f1"] for round_ in repeated.values()]

    chosen = max((name for name in cv if name != BASELINE), key=lambda name: np.mean(cv[name]))
    dev_models = {name: factory().fit(x_dev, y_dev) for name, factory in factories.items()}
    holdout_p = {name: model.predict_proba(x_holdout)[:, 1] for name, model in dev_models.items()}
    holdout_p[BLEND] = blend(holdout_p, BLEND_WEIGHTS)
    holdout = {name: evaluate(y_holdout, p, thresholds[name]) for name, p in holdout_p.items()}
    ci = paired_bootstrap(y_holdout, holdout_p[BASELINE], holdout_p[chosen],
                          BASELINE_THRESHOLD, thresholds[chosen])
    improvements = [new - old for new, old in zip(cv[chosen], cv[BASELINE])]
    accept = min(improvements) >= 0 and np.mean(improvements) >= .001 and (
        holdout[chosen]["macro_f1"] > holdout[BASELINE]["macro_f1"]
    )
    label_noise = {
        name: model.steps[-1][1].noise_rates_.tolist()
        for name, model in dev_models.items() if "с шумом меток" in name
    }
    result = {
        "seeds": SEEDS, "development_rows": len(x_dev), "holdout_rows": len(x_holdout),
        "oof_macro_f1": cv, "thresholds": thresholds, "holdout": holdout,
        "candidate_by_cv": chosen, "baseline": BASELINE,
        "candidate_cv_improvements": improvements, "candidate_holdout_delta_interval": ci,
        "candidate_accepted": bool(accept), "fitted_label_noise_parameters": label_noise,
    }
    target = ROOT / "round3"
    target.mkdir(exist_ok=True)
    if accept:
        weights = BLEND_WEIGHTS if chosen == BLEND else {chosen: 1.}
        models = {name: factories[name]().fit(x, y) for name in weights}
        submission = make_submission(test, template, models, weights, thresholds[chosen])
        submission.to_csv(target / "submission.csv", index=False, encoding="utf-8")
        joblib.dump({
            "name": chosen, "models": models, "parts": weights, "threshold": thresholds[chosen],
            "features": FEATURES, "categories": {name: sorted(x[name].unique()) for name in CATEGORICAL_FEATURES},
        }, target / "model.joblib", compress=3)
    (target / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
