"""Обучение, независимая оценка и сборка файлов для Kaggle и сервиса."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from features import BINARY_FEATURES, CATEGORICAL_FEATURES, FEATURES, ID, NUMERIC_FEATURES, TARGET

ROOT = Path(__file__).resolve().parent
SEED = 42
BASELINE = "Логистическая регрессия, порог 0.50"
DUMMY = "Частый класс"
CONTINUOUS_FEATURES = [col for col in NUMERIC_FEATURES if col not in BINARY_FEATURES]


def load_data(data_dir):
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    sample = pd.read_csv(data_dir / "sample_submission.csv")
    if set(train) != {ID, TARGET, *FEATURES} or set(test) != {ID, *FEATURES}:
        raise ValueError("Состав столбцов train.csv или test.csv не совпадает со словарём данных.")
    if set(train[TARGET]) != {0, 1}:
        raise ValueError("В train.csv требуются оба класса, 0 и 1, без пропусков.")
    if not all(frame[ID].notna().all() and frame[ID].is_unique for frame in (train, test, sample)):
        raise ValueError("В каждом файле id должны быть заполненными и уникальными.")
    if set(train[ID]) & set(test[ID]):
        raise ValueError("Обучающие и тестовые id пересекаются.")
    if list(sample) != [ID, TARGET] or set(sample[ID]) != set(test[ID]):
        raise ValueError("Шаблон должен содержать id,dropout и все id из test.csv.")
    return train, test, sample


def make_logistic(*, transform=None, class_weight=None, strength=1):
    numeric = StandardScaler() if transform is None else transform
    preprocessing = ColumnTransformer(
        [
            ("numeric", numeric, CONTINUOUS_FEATURES),
            ("binary", "passthrough", BINARY_FEATURES),
            ("category", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    return make_pipeline(
        preprocessing,
        LogisticRegression(C=strength, class_weight=class_weight, max_iter=2_000, random_state=SEED),
    )


def make_catboost(depth, iterations, *, class_weight=None):
    return CatBoostClassifier(
        cat_features=CATEGORICAL_FEATURES,
        auto_class_weights=class_weight,
        depth=depth,
        iterations=iterations,
        learning_rate=0.035,
        l2_leaf_reg=6,
        loss_function="Logloss",
        random_seed=SEED,
        thread_count=3,
        allow_writing_files=False,
        verbose=False,
    )


def candidate_models():
    return {
        "Логистическая регрессия": make_logistic,
        "Логистическая регрессия с весами": lambda: make_logistic(class_weight="balanced"),
        "Логистическая регрессия с квадратичными признаками": lambda: make_logistic(
            transform=make_pipeline(
                StandardScaler(), PolynomialFeatures(degree=2, include_bias=False), StandardScaler()
            ),
            strength=0.1,
        ),
        "Логистическая регрессия со сплайнами": lambda: make_logistic(
            transform=SplineTransformer(n_knots=5, degree=3, knots="quantile", include_bias=False),
            strength=10,
        ),
        "CatBoost depth=3": lambda: make_catboost(3, 500),
        "CatBoost depth=5": lambda: make_catboost(5, 550),
        "CatBoost depth=3 с весами": lambda: make_catboost(3, 500, class_weight="Balanced"),
    }


def predict_scores(model, features):
    with threadpool_limits(limits=3):
        return model.predict_proba(features)[:, 1]


def oof_scores(factory, features, target, folds):
    scores = np.empty(len(target))
    for fit, validation in folds:
        with threadpool_limits(limits=3):
            model = factory().fit(features.iloc[fit], target.iloc[fit])
        scores[validation] = predict_scores(model, features.iloc[validation])
    return scores


def choose_threshold(target, scores):
    thresholds = np.arange(1, 200) / 200
    positive = np.asarray(target, dtype=bool)
    predicted = scores[:, None] >= thresholds
    tp = np.count_nonzero(predicted[positive], axis=0)
    fp = np.count_nonzero(predicted[~positive], axis=0)
    fn = positive.sum() - tp
    tn = (~positive).sum() - fp
    f1 = tp / (2 * tp + fp + fn) + tn / (2 * tn + fp + fn)
    best = np.flatnonzero(np.isclose(f1, f1.max(), atol=1e-12, rtol=0))
    index = min(best, key=lambda i: abs(thresholds[i] - 0.5))
    return float(thresholds[index])


def evaluate(target, scores, threshold):
    predicted = (scores >= threshold).astype(int)
    precision, recall, f1, counts = precision_recall_fscore_support(
        target, predicted, labels=[0, 1], zero_division=0
    )
    return {
        "threshold": threshold,
        "macro_f1": float(f1.mean()),
        "precision_1": float(precision[1]),
        "recall_1": float(recall[1]),
        "f1_0": float(f1[0]),
        "f1_1": float(f1[1]),
        "average_precision": float(average_precision_score(target, scores)),
        "support_1": int(counts[1]),
        "confusion_matrix": confusion_matrix(target, predicted, labels=[0, 1]).tolist(),
    }


def select_model(x_dev, y_dev):
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(x_dev, y_dev))
    models = candidate_models()
    comparison = {}
    for name, factory in models.items():
        scores = oof_scores(factory, x_dev, y_dev, folds)
        if name == "Логистическая регрессия":
            comparison[BASELINE] = evaluate(y_dev, scores, 0.5)
        threshold = choose_threshold(y_dev, scores)
        comparison[name] = evaluate(y_dev, scores, threshold)
        print(
            f"{name}: OOF Macro-F1={comparison[name]['macro_f1']:.4f}, "
            f"Recall(1)={comparison[name]['recall_1']:.4f}, порог={threshold:.3f}",
            flush=True,
        )
    chosen = max(
        models, key=lambda name: (comparison[name]["macro_f1"], comparison[name]["recall_1"])
    )
    return chosen, comparison[chosen]["threshold"], models[chosen], comparison


def error_summary(features, target, scores, threshold):
    markers = pd.DataFrame(
        {"actual": np.asarray(target), "prediction": (scores >= threshold).astype(int)},
        index=features.index,
    )
    groups = {
        "TN": (0, 0),
        "FP": (0, 1),
        "FN": (1, 0),
        "TP": (1, 1),
    }
    columns = ["sem1_gpa", "attendance_pct", "study_hours_week", "stress_index", "tuition_debt"]
    result = {}
    for group, (actual, predicted) in groups.items():
        mask = markers.actual.eq(actual) & markers.prediction.eq(predicted)
        medians = features.loc[mask, columns].median().dropna().to_dict()
        result[group] = {
            "rows": int(mask.sum()),
            "median_score": float(np.median(scores[mask])) if mask.any() else None,
            "feature_medians": medians,
        }
    return result


def make_submission(model, threshold, test, sample):
    labels = (predict_scores(model, test[FEATURES]) >= threshold).astype(int)
    by_id = pd.Series(labels, index=test[ID])
    return sample.assign(dropout=sample[ID].map(by_id).astype(int))


def run(train, test, sample, output_dir):
    x, y = train[FEATURES], train[TARGET]
    x_dev, x_holdout, y_dev, y_holdout = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=SEED
    )
    chosen, threshold, factory, cv = select_model(x_dev, y_dev)

    with threadpool_limits(limits=3):
        baseline = make_logistic().fit(x_dev, y_dev)
        dummy = DummyClassifier(strategy="most_frequent").fit(x_dev, y_dev)
        validated_model = factory().fit(x_dev, y_dev)
    flat_scores = predict_scores(dummy, x_holdout)
    baseline_scores = predict_scores(baseline, x_holdout)
    final_scores = predict_scores(validated_model, x_holdout)

    def score_with_selected_threshold(estimator, inputs, labels):
        predictions = (predict_scores(estimator, inputs) >= threshold).astype(int)
        return f1_score(labels, predictions, average="macro", zero_division=0)

    importance = permutation_importance(
        validated_model, x_holdout, y_holdout, scoring=score_with_selected_threshold,
        n_repeats=5, random_state=SEED,
    )
    importance_table = pd.Series(importance.importances_mean, index=FEATURES).sort_values(ascending=False)
    holdout = {
        DUMMY: evaluate(y_holdout, flat_scores, 0.5),
        BASELINE: evaluate(y_holdout, baseline_scores, 0.5),
        chosen: evaluate(y_holdout, final_scores, threshold),
    }
    metrics = {
        "seed": SEED,
        "dev_rows": len(x_dev),
        "holdout_rows": len(x_holdout),
        "selected_model": chosen,
        "threshold": threshold,
        "cv_oof": cv,
        "holdout": holdout,
        "error_summary": error_summary(x_holdout, y_holdout, final_scores, threshold),
        "holdout_permutation_importance": importance_table.to_dict(),
    }
    print(pd.DataFrame(holdout).T[["macro_f1", "precision_1", "recall_1", "f1_1"]].to_string())

    with threadpool_limits(limits=3):
        model = factory().fit(x, y)
    bundle = {
        "model": model,
        "name": chosen,
        "threshold": threshold,
        "features": FEATURES,
        "categories": {field: sorted(x[field].unique().tolist()) for field in CATEGORICAL_FEATURES},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_dir / "model.joblib", compress=3)
    submission = make_submission(model, threshold, test, sample)
    submission.to_csv(output_dir / "submission.csv", index=False, encoding="utf-8")
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    run(*load_data(args.data_dir), args.output_dir)
