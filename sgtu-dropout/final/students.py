import os

os.environ.update(
    OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", LOKY_MAX_CPU_COUNT="3"
)
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from scipy.special import ndtr, expit
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

root = Path(__file__).resolve().parent
source = Path(
    os.environ.get("DROPOUT", (root / "data" if (root / "data").exists() else root.parent / "data"))
)


def read(name):
    if source.is_dir():
        return pd.read_csv(source / name)
    with zipfile.ZipFile(source) as z:
        return pd.read_csv(z.open(name))


train, test, sample = [read(f + ".csv") for f in ("train", "test", "sample_submission")]
y = train.dropout.to_numpy()
X = train.drop(columns=["id", "dropout"])
T = test.drop(columns="id")
binary = ["international", "first_generation", "scholarship", "tuition_debt"]
cat = ["gender", "program"]
cont = [c for c in X if c not in cat + binary]
core = [
    "first_generation",
    "scholarship",
    "admission_score",
    "attendance_pct",
    "study_hours_week",
    "part_time_job_hours",
    "lms_logins_week",
    "stress_index",
    "commute_km",
    "tuition_debt",
    "sem1_gpa",
]


def mlp(seed=42):
    return make_pipeline(
        ColumnTransformer(
            [
                ("numeric", StandardScaler(), cont),
                ("binary", "passthrough", binary),
                (
                    "category",
                    OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                    cat,
                ),
            ]
        ),
        MLPClassifier(
            hidden_layer_sizes=(32, 12),
            activation="tanh",
            alpha=0.1,
            early_stopping=True,
            validation_fraction=0.10,
            max_iter=300,
            n_iter_no_change=22,
            random_state=seed,
        ),
    )


def design(x, kind):
    a = x[core].astype(float).copy()
    if kind in ("log", "rich", "curve", "prior"):
        a["lms_logins_week"] = np.log1p(a.lms_logins_week)
    if kind in ("rich", "curve"):
        for col in [
            "lms_logins_week",
            "commute_km",
            "part_time_job_hours",
            "sem1_gpa",
            "study_hours_week",
            "attendance_pct",
            "stress_index",
        ]:
            v = a[col]
            a[col + "2"] = v**2
        a["overwork"] = np.maximum(a.part_time_job_hours - 15, 0)
        a["far"] = np.maximum(a.commute_km - 20, 0)
        a["low"] = np.maximum(2 - a.sem1_gpa, 0)
        a["under"] = np.maximum(70 - a.attendance_pct, 0)
        a["low_study"] = np.maximum(5 - a.study_hours_week, 0)
        a["ai"] = np.log1p(x.ai_tool_hours_week)
    if kind in ("prior", "rich"):
        a = pd.concat([a, pd.get_dummies(x[[c for c in x if c not in core]], dtype=float)], axis=1)
    return a


def fit_linear(x, y, kind, loss):
    a = design(x, kind)
    scale = StandardScaler().fit(a)
    z = np.column_stack([np.ones(len(a)), scale.transform(a)])
    reg = np.array(
        [0]
        + [
            1
            if c in core
            else (
                120 if c.endswith("2") or c in ["low", "far", "overwork", "under", "low_study"] else 1400
            )
            for c in a
        ]
    )
    if kind == "prior":
        reg = reg * 1.6
    sign = y * 2 - 1

    def obj(w):
        v = (z @ w) * sign
        if loss == "probit":
            p = ndtr(v).clip(1e-14)
            grad = -np.exp(-0.5 * v**2) / np.sqrt(2 * np.pi) / p
            err = -np.log(p)
        else:
            p = expit(v)
            if loss == "brier":
                err = 4 * (1 - p) ** 2
                grad = -8 * p * (1 - p) ** 2
            else:
                err = np.logaddexp(-v, 0)
                grad = p - 1
        return err.sum() + 0.5 * w @ (reg * w), z.T @ (grad * sign) + reg * w

    w = minimize(
        obj, np.zeros(z.shape[1]), method="L-BFGS-B", jac=True, options={"ftol": 1e-12, "maxiter": 250}
    )
    assert w.success
    return (kind, loss, scale, w.x)


def predict(model, x):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    kind, loss, scale, w = model
    z = (
        scale.transform(design(x, kind).reindex(columns=scale.feature_names_in_, fill_value=0)) @ w[1:]
        + w[0]
    )
    return ndtr(z) if loss == "probit" else expit(z)


def fit_one(name, x, y):
    if name.startswith("mlp"):
        return mlp(int(name[3:])).fit(x, y)
    if name == "full":
        return make_pipeline(
            ColumnTransformer(
                [
                    ("n", StandardScaler(), cont),
                    ("b", "passthrough", binary),
                    ("c", OneHotEncoder(drop="first"), cat),
                ]
            ),
            LogisticRegression(C=1.0, max_iter=1000),
        ).fit(x, y)
    return fit_linear(x, y, *name.split("_"))
