"""Reproduce the exact competition files on the original competition data."""

from pathlib import Path
import argparse
import os

os.environ.update(
    OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", LOKY_MAX_CPU_COUNT="4"
)
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

root = Path(__file__).resolve().parent
default = "bike_rhythm"
second = "bike_context"
choices = [default, second]


def build(name=default, retrain=True):
    if name not in choices:
        raise ValueError(name)
    import bike_final as case

    if retrain:
        return case.export(name)
    bundle = joblib.load(root / ("model.joblib" if name == default else "model_2.joblib"))
    from bike_trees import predict_tree

    calendar = joblib.load(root / "calendar.joblib")["calendar"]
    values = {}
    for key in bundle["weights"]:
        values[key] = np.ones(len(case.y))
        model = bundle["models"][key]
        values[key][~case.known] = (
            predict_tree(key, model, calendar) if key.startswith("cat_") else case.estimate(key, model)
        )
    return case.submit(name, case.combine(name, values, bundle["weights"]))


def verify(name=default, retrain=True):
    with threadpool_limits(1):
        prediction = build(name, retrain)
    expected = pd.read_csv(root / ("submission.csv" if name == default else "submission_2.csv"))
    assert prediction.columns.to_list() == expected.columns.to_list()
    assert prediction.id.is_unique and np.array_equal(prediction.id, expected.id)
    error = np.max(abs(prediction.iloc[:, 1].values - expected.iloc[:, 1].values))
    print(name, len(prediction), "maximum absolute difference", error, flush=True)
    assert np.isfinite(prediction.iloc[:, 1]).all() and prediction.iloc[:, 1].ge(0).all()
    if not retrain:
        assert error < 0.001, "Saved model does not reproduce the contest forecast"
    return prediction


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--name", choices=choices, default=default)
    args = parser.parse_args()
    verify(args.name, args.train)
