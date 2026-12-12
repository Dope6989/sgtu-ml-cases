"""Train and serve the case3-game v7 ensemble supplied by andreyforever2008."""

from .precision import aligned_log1p
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits


RAW_COLUMNS = (
    "id", "title", "genre", "year", "indie", "team", "price", "multi", "early",
    "pad", "languages", "size", "wishlist", "trailer", "platform", "engine",
    "age", "eur", "gbp", "budget",
)
CATEGORICAL = ["genre", "engine", "age"]
AGE_RATINGS = (3, 7, 12, 16, 18)
RANGES = {
    "year": (2012, 2025), "team": (1, 3000), "price": (0, 300),
    "languages": (1, 100), "size": (0, 700), "wishlist": (0, 6000),
    "trailer": (0, 100000),
}
INTEREST_PAIRS = (("wishlist", "trailer"), ("trailer", "wishlist"))
SQUARED = ["wishlist", "trailer", "team", "price", "size", "languages"]
SEEDS = (71, 391, 974, 1307, 2391)
STRONG_FEATURES = {
    "wishlist", "trailer", "indie", "multi", "early", "pad", "price", "price_square", "free",
}
FULL_WEIGHT_PREFIXES = ("genre_", "age_", "wishlist_missing", "trailer_missing")


def input_features(raw, bins=None):
    base = raw.drop(columns=["id", "title", "platform", "eur", "gbp", "budget"]).copy()
    # Keep one rating's category independent of missing ratings in adjacent rows.
    age = pd.to_numeric(base["age"], errors="coerce")
    base["age"] = age.where(age.isin(AGE_RATINGS)).astype("Int64")
    for column in CATEGORICAL:
        base[column] = base[column].astype("string").fillna("missing").astype(object)
    for column, (low, high) in RANGES.items():
        base[column] = base[column].where(base[column].between(low, high))
    base["free"] = np.where(base.price.isna(), np.nan, base.price.eq(0).astype(float))
    logged = base.copy()
    for column in RANGES:
        logged[f"{column}_missing"] = logged[column].isna().astype(float)
        if column != "year":
            logged[column] = aligned_log1p(logged[column], bins)
    return logged


def auxiliary_features(logged, primary):
    return pd.get_dummies(
        logged.drop(columns=[primary, f"{primary}_missing"]), columns=CATEGORICAL, dtype=float,
    )


def fit_interest_models(logged, fold):
    models = {}
    for primary, other in INTEREST_PAIRS:
        observed = fold[logged[primary].iloc[fold].notna().to_numpy()]
        auxiliary = auxiliary_features(logged, primary)
        estimator = HistGradientBoostingRegressor(
            max_iter=130, max_leaf_nodes=9, min_samples_leaf=55, l2_regularization=7, random_state=42,
        ).fit(auxiliary.iloc[observed], logged[primary].iloc[observed])
        models[primary] = {
            "estimator": estimator,
            "columns": auxiliary.columns.tolist(),
            "other_center": logged[other].iloc[fold].median(),
        }
    return models


def impute_interest(raw, logged, models):
    data = logged.copy()
    data["budget_log"] = np.log1p(raw.budget)
    data["budget_observed"] = raw.budget.notna().astype(float)
    for primary, other in INTEREST_PAIRS:
        fitted = models[primary]
        missing = logged[primary].isna()
        if missing.any():
            auxiliary = auxiliary_features(logged.loc[missing], primary)
            auxiliary = auxiliary.reindex(columns=fitted["columns"], fill_value=0)
            data.loc[missing, primary] = fitted["estimator"].predict(auxiliary)
        data[f"{primary}_missing_x_{other}"] = (
            (logged[other] - fitted["other_center"]).fillna(0) * missing
        )
    return data


def add_nonlinear_features(data, centers):
    for column in SQUARED:
        data[f"{column}_square"] = (data[column] - centers[column]) ** 2
    data["interest_interaction"] = (
        (data.wishlist - centers["wishlist"]) * (data.trailer - centers["trailer"])
    )
    return data


def fit_member(raw, logged, target, fold):
    interest_models = fit_interest_models(logged, fold)
    data = impute_interest(raw, logged, interest_models)
    centers = data.iloc[fold][SQUARED].median().to_dict()
    data = add_nonlinear_features(data, centers)
    continuous = list(RANGES)
    other = [column for column in data if column not in CATEGORICAL + continuous]
    preprocessor = ColumnTransformer([
        ("cats", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("other", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), other),
        ("continuous", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), continuous),
    ]).fit(data.iloc[fold])
    names = [name.split("__", 1)[1] for name in preprocessor.get_feature_names_out()]
    scales = np.array([
        3 if name in STRONG_FEATURES else 1 if name.startswith(FULL_WEIGHT_PREFIXES) else 0.12
        for name in names
    ])
    matrix = preprocessor.transform(data) * scales
    estimator = LogisticRegression(C=0.04, max_iter=500, tol=1e-7).fit(matrix[fold], target[fold])
    return {
        "interest_models": interest_models, "centers": centers, "preprocessor": preprocessor,
        "scales": scales, "estimator": estimator,
    }, estimator.decision_function(matrix)


def member_logits(raw, logged, member):
    data = impute_interest(raw, logged, member["interest_models"])
    data = add_nonlinear_features(data, member["centers"])
    matrix = member["preprocessor"].transform(data) * member["scales"]
    return member["estimator"].decision_function(matrix)


def predict(bundle, profiles):
    """Score game profiles named with the original Kaggle CSV headers."""
    raw = profiles.rename(columns=bundle["input_columns"]).reindex(columns=RAW_COLUMNS)
    logged = input_features(raw)
    with threadpool_limits(limits=2):
        logits = np.mean([member_logits(raw, logged, member) for member in bundle["members"]], axis=0)
    return expit(logits)


def train(data_dir):
    train_rows = pd.read_csv(data_dir / "train.csv")
    test_rows = pd.read_csv(data_dir / "test.csv")
    template = pd.read_csv(data_dir / "sample_submission_05.csv")
    if list(train_rows.columns) != [*test_rows.columns, "target"]:
        raise ValueError("Training and test headers differ from the v7 layout.")
    if not test_rows.id.is_unique or not test_rows.id.equals(template.id):
        raise ValueError("Test IDs differ from the submission template.")

    input_columns = dict(zip(test_rows.columns, RAW_COLUMNS, strict=True))
    target = train_rows.pop("target").to_numpy()
    raw = pd.concat([train_rows, test_rows], ignore_index=True).rename(columns=input_columns)
    logged = input_features(raw)
    members, fold_auc, test_logits = [], [], []
    with threadpool_limits(limits=2):
        for seed in SEEDS:
            folds = StratifiedKFold(5, shuffle=True, random_state=seed)
            for fold, validation in folds.split(train_rows, target):
                member, logits = fit_member(raw, logged, target, fold)
                members.append(member)
                fold_auc.append(roc_auc_score(target[validation], logits[validation]))
                test_logits.append(logits[len(target):])
            print(f"Seed {seed}: {len(members)} fitted members", flush=True)

    bundle = {"name": "v7", "input_columns": input_columns, "members": members}
    probabilities = expit(np.mean(test_logits, axis=0))
    np.testing.assert_allclose(predict(bundle, test_rows), probabilities, rtol=0, atol=1e-12)
    return bundle, template.assign(target=probabilities), float(np.mean(fold_auc))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("output", type=Path, help="Path to the serialized v7 model")
    args = parser.parse_args()
    bundle, predictions, mean_auc = train(args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.output, compress=3)
    predictions.to_csv(args.output.with_name("submission_rebuilt.csv"), index=False)
    print(f"Mean validation ROC-AUC: {mean_auc:.8f}")


if __name__ == "__main__":
    main()
