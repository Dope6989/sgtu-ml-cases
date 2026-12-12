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
default = "student_blend"
second = "submission_mlp"
choices = [default, second]


def build(name=default, retrain=True):
    if name not in choices:
        raise ValueError(name)
    import student_final as case

    if retrain:
        return case.write(name)
    bundle = joblib.load(root / ("model.joblib" if name == default else "model_2.joblib"))
    prob, labels = case.infer(bundle, case.T)
    q = case.sample.copy()
    q["dropout"] = q.id.map(pd.Series(labels, index=case.test.id))
    q.to_csv(root / (name + ".csv"), index=False)
    return q


def verify(name=default, retrain=True):
    with threadpool_limits(1):
        prediction = build(name, retrain)
    expected = pd.read_csv(root / ("submission.csv" if name == default else "submission_2.csv"))
    assert prediction.columns.to_list() == expected.columns.to_list()
    assert prediction.id.is_unique and np.array_equal(prediction.id, expected.id)
    error = np.max(abs(prediction.iloc[:, 1].values - expected.iloc[:, 1].values))
    print(name, len(prediction), "maximum absolute difference", error, flush=True)
    assert error == 0 and prediction.dropout.isin([0, 1]).all()
    return prediction


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--name", choices=choices, default=default)
    args = parser.parse_args()
    verify(args.name, args.train)
