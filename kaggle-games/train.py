"""Обучение и сборка результата для конкретного соревнования."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, mean_absolute_error, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text())
TASK, TARGET = CONFIG["task"], CONFIG["target"]
SEED = 42
DAY, HOUR, OPEN = "День наблюдения", "Час", "Работа велопроката"
TEMP, WIND = "Температура воздуха, °C", "Скорость ветра, м/с"
KELVIN, KMH = "Температура воздуха, К", "Скорость ветра, км/ч"
PROBLEM = "classification" if TASK != "bikes" else "regression"
CLASS = TASK == "jobs"
GAME_UNUSED = ["Название игры", "Платформа", "Цена в евро", "Цена в фунтах"]


def read_data():
    train = pd.read_csv(ROOT / "data/train.csv")
    test = pd.read_csv(ROOT / "data/test.csv")
    sample = pd.read_csv(ROOT / "data" / CONFIG["sample"])
    if set(train) != set(test) | {TARGET} or list(sample) != ["id", TARGET]:
        raise ValueError("CSV не соответствует схеме конкурса.")
    for frame in (train, test, sample):
        if frame["id"].isna().any() or not frame["id"].is_unique:
            raise ValueError("Входной CSV должен содержать заполненные уникальные id.")
    if set(test.id) != set(sample.id) or set(test.id) & set(train.id):
        raise ValueError("Проверьте соответствие id шаблону и непересечение train/test.")
    return train, test, sample


def prepare(frame):
    x = frame.drop(columns=["id", TARGET], errors="ignore").copy()
    if TASK == "games":
        x = x.drop(columns=GAME_UNUSED, errors="ignore")
        limits = {
            "Год выпуска": (1990, 2100), "Размер команды": (1, 5000),
            "Цена в долларах": (0, 300), "Количество поддерживаемых языков": (1, 120),
            "Размер игры (ГБ)": (0, 500),
            "Добавления в список желаемого (тыс.)": (0, 100000),
            "Просмотры трейлера (тыс.)": (0, 1000000),
            "Бюджет издателя (тыс.)": (0, 1000000),
        }
        for col, (low, high) in limits.items():
            x[col] = x[col].where(x[col].between(low, high))
            if col not in ("Год выпуска", "Количество поддерживаемых языков"):
                x[col] = np.log1p(x[col])
    if TASK == "bikes":
        bounds = {
            HOUR: (0, 23), TEMP: (-45, 50), WIND: (0, 40),
            "Влажность, %": (0, 100), "Видимость, м": (0, 30000),
            "Температура точки росы, °C": (-60, 50), "Солнечная радиация, МДж/м²": (0, 7),
            "Количество осадков, мм": (0, 150), "Высота снежного покрова, см": (0, 100),
        }
        for col, (low, high) in bounds.items():
            x[col] = x[col].where(x[col].between(low, high))
        x[TEMP] = (x[KELVIN] - 273.15).combine_first(x[TEMP])
        x[WIND] = (x[KMH] / 3.6).combine_first(x[WIND])
        dew = "Температура точки росы, °C"
        x[dew] = x[dew].where(x[dew] <= x[TEMP] + 1)
        x = x.drop(columns=[KELVIN, KMH])
        x["Дефицит точки росы"] = x[TEMP] - x[dew]
        for col, period in ((DAY, 365), (HOUR, 24)):
            angle = x[col] * (2 * np.pi / period)
            x[f"{col} — sin"] = np.sin(angle)
            x[f"{col} — cos"] = np.cos(angle)
        x["Выходной"] = x["День недели"].isin(["Суббота", "Воскресенье"]).astype(int)
    categories = [col for col in x if x[col].dtype == object or isinstance(x[col].dtype, pd.StringDtype)]
    for col in categories:
        x[col] = x[col].fillna("Неизвестно").astype(str)
    return x


def training_rows(train):
    if TASK != "bikes":
        return train.reset_index(drop=True)
    valid = train.loc[train[HOUR].between(0, 23)].copy()
    return (
        valid.assign(_missing=prepare(valid).isna().sum(axis=1))
        .sort_values("_missing", kind="stable").drop_duplicates([DAY, HOUR])
        .drop(columns="_missing").reset_index(drop=True)
    )


def contenders(x):
    cats = list(x.select_dtypes(include=["object", "string"]).columns)
    nums = [col for col in x if col not in cats]
    preprocessor = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), nums),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
    ])
    cat = dict(
        cat_features=cats, verbose=False, random_seed=SEED, thread_count=2,
        allow_writing_files=False, learning_rate=0.045, l2_leaf_reg=6,
    )
    if TASK == "bikes":
        return {
            "Медиана": lambda: DummyRegressor(strategy="median"),
            "HistGradientBoosting MAE": lambda: make_pipeline(
                preprocessor, HistGradientBoostingRegressor(loss="absolute_error", max_iter=500,
                max_leaf_nodes=31, learning_rate=0.07, random_state=SEED, early_stopping=False)
            ),
            "CatBoost RMSE, глубина 6": lambda: CatBoostRegressor(**cat, iterations=1100, depth=6),
            "CatBoost RMSE, глубина 8": lambda: CatBoostRegressor(**cat, iterations=1050, depth=8),
            "CatBoost MAE, глубина 6": lambda: CatBoostRegressor(**cat, iterations=1100, depth=6, loss_function="MAE"),
        }
    models = {
        "Частый класс": lambda: DummyClassifier(strategy="prior"),
        "Логистическая регрессия": lambda: make_pipeline(
            preprocessor, LogisticRegression(max_iter=2000, C=0.2, random_state=SEED)
        ),
    }
    if TASK == "jobs":
        models.update({
            "Логистическая регрессия, свободная регуляризация": lambda: make_pipeline(
                preprocessor, LogisticRegression(max_iter=2000, C=1, random_state=SEED)
            ),
            "SVM RBF": lambda: make_pipeline(
                preprocessor, SVC(C=3, probability=True, random_state=SEED)
            ),
            "ExtraTrees": lambda: make_pipeline(
                preprocessor, ExtraTreesClassifier(n_estimators=500, min_samples_leaf=3,
                max_features=0.65, n_jobs=2, random_state=SEED)
            ),
        })
    for depth, iterations in ((4, 500), (6, 650)):
        models[f"CatBoost, глубина {depth}"] = (
            lambda depth=depth, iterations=iterations: CatBoostClassifier(
                **cat, iterations=iterations, depth=depth
            )
        )
    return models


def scores(model, x):
    if PROBLEM == "classification":
        return model.predict_proba(x)[:, 1]
    result = np.maximum(0, model.predict(x))
    return np.where(x[OPEN].eq("Нет"), 0.0, result)


def metric(y, p, threshold=0.5):
    if TASK == "bikes":
        return float(mean_absolute_error(y, p))
    if CLASS:
        return float(f1_score(y, p >= threshold, average="macro", zero_division=0))
    return float(roc_auc_score(y, p))


def choose_threshold(y, p):
    truth = np.asarray(y, dtype=bool)
    grid = np.arange(20, 181) / 200
    labels = p[:, None] >= grid
    tp = labels[truth].sum(axis=0)
    fp = labels[~truth].sum(axis=0)
    fn, tn = truth.sum() - tp, (~truth).sum() - fp
    f1 = tp / (2 * tp + fp + fn) + tn / (2 * tn + fp + fn)
    best = np.flatnonzero(np.isclose(f1, f1.max(), atol=1e-12, rtol=0))
    return float(grid[min(best, key=lambda i: abs(grid[i] - 0.5))])


def evaluate(y, prediction, threshold):
    result = {CONFIG["metric"]: metric(y, prediction, threshold)}
    if PROBLEM == "classification":
        labels = prediction >= threshold
        result.update(
            average_precision=float(average_precision_score(y, prediction)),
            recall_1=float(recall_score(y, labels, zero_division=0)),
            precision_1=float(precision_score(y, labels, zero_division=0)),
            confusion_matrix=confusion_matrix(y, labels, labels=[0, 1]).tolist(),
        )
    else:
        errors = np.abs(np.asarray(y) - prediction)
        result["медиана абсолютной ошибки"] = float(np.median(errors))
        result["90-й перцентиль абсолютной ошибки"] = float(np.quantile(errors, 0.9))
    return result


def metadata(train, test):
    result = {}
    for field in test:
        if field == "id" or (TASK == "games" and field in GAME_UNUSED):
            continue
        column = train[field].dropna()
        if pd.api.types.is_numeric_dtype(column):
            result[field] = {"example": float(column.median()), "kind": "number"}
        else:
            options = column.value_counts().index.tolist()
            result[field] = {"example": options[0], "kind": "category", "options": options}
    return result


def predict(bundle, frame):
    x = prepare(frame).reindex(columns=bundle["processed_columns"])
    with threadpool_limits(limits=2):
        return scores(bundle["model"], x)


def run():
    train, test, sample = read_data()
    cleaned = training_rows(train)
    x, y = prepare(cleaned), cleaned[TARGET]
    if TASK == "bikes":
        groups = cleaned[DAY]
        dev, holdout = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(x, y, groups))
        folds = list(GroupKFold(n_splits=4, shuffle=True, random_state=SEED).split(x.iloc[dev], y.iloc[dev], groups.iloc[dev]))
    else:
        dev, holdout = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED)
        folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(x.iloc[dev], y.iloc[dev]))
    x_dev, y_dev = x.iloc[dev], y.iloc[dev]
    models = contenders(x_dev)
    baseline = next(iter(models))
    comparison, thresholds = {}, {}
    with threadpool_limits(limits=2):
        for name, factory in models.items():
            p = np.zeros(len(dev))
            for fit, valid in folds:
                model = factory().fit(x_dev.iloc[fit], y_dev.iloc[fit])
                p[valid] = scores(model, x_dev.iloc[valid])
            thresholds[name] = choose_threshold(y_dev, p) if CLASS and name != baseline else 0.5
            comparison[name] = metric(y_dev, p, thresholds[name])
            print(f"{name}: {CONFIG['metric']} {comparison[name]:.5f}", flush=True)

        pick = min if TASK == "bikes" else max
        chosen = pick((name for name in models if name != baseline), key=comparison.get)
        threshold = thresholds[chosen]
        holdout_result = {}
        for name in dict.fromkeys([baseline, list(models)[1], chosen]):
            estimator = models[name]().fit(x_dev, y_dev)
            p = scores(estimator, x.iloc[holdout])
            holdout_result[name] = evaluate(y.iloc[holdout], p, thresholds[name])
        final = models[chosen]().fit(x, y)
    bundle = {
        "model": final, "name": chosen, "threshold": threshold,
        "processed_columns": x.columns.tolist(), "fields": metadata(cleaned, test),
    }
    p = predict(bundle, test)
    output = (p >= threshold).astype(int) if CLASS else p
    if not np.isfinite(output).all():
        raise ValueError("Прогноз содержит пропуски или бесконечные значения.")
    submission = sample.assign(**{TARGET: sample.id.map(pd.Series(output, index=test.id))})
    report = {
        "selected_model": chosen, "threshold": threshold, "seed": SEED,
        "raw_train_rows": len(train), "processed_train_rows": len(cleaned),
        "development_rows": len(dev), "holdout_rows": len(holdout),
        "cv": comparison, "holdout": holdout_result,
    }
    joblib.dump(bundle, ROOT / "model.joblib", compress=3)
    submission.to_csv(ROOT / "submission.csv", index=False, encoding="utf-8")
    (ROOT / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
