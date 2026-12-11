"""Воспроизводимые прогнозы альтернативных моделей оттока."""
import json
from pathlib import Path

import joblib
import pandas as pd
from pandas.testing import assert_frame_equal
from threadpoolctl import threadpool_limits

from features import FEATURES, ID, TARGET
from round3_models import candidates
from run_round3 import make_submission
from train import load_data

ROOT = Path(__file__).resolve().parent
VARIANTS = {
    "probit_noise": "Пробит с шумом меток",
    "logit_noise": "Логит с шумом меток",
    "mlp": "Нейросеть MLP",
}


def export():
    train, test, template = load_data(ROOT / "data")
    metrics = json.loads((ROOT / "round3" / "metrics.json").read_text())
    baseline = pd.read_csv(ROOT / "submission.csv")
    assert baseline[ID].equals(template[ID])
    factories = candidates()
    exported = {}
    for slug, name in VARIANTS.items():
        threshold = metrics["thresholds"][name]
        model = factories[name]().fit(train[FEATURES], train[TARGET])
        prediction = make_submission(test, template, {name: model}, {name: 1.0}, threshold)
        filename = f"submission_{slug}.csv"
        output = ROOT / "round3" / filename
        prediction.to_csv(output, index=False, encoding="utf-8")
        assert_frame_equal(pd.read_csv(output), prediction)
        joblib.dump({"model": model, "threshold": threshold, "features": FEATURES, "name": name},
                    ROOT / "round3" / f"model_{slug}.joblib", compress=3)
        print(f"{filename} · {len(prediction)} строк · порог {threshold:.3f} · "
              f"класс 1 у {prediction[TARGET].sum()} · "
              f"отличается от первой отправки на {prediction[TARGET].ne(baseline[TARGET]).sum()} строках")
        exported[slug] = prediction[TARGET]
    for slug in ("logit_noise", "mlp"):
        print(f"Различия между пробитом и {slug}",
              exported["probit_noise"].ne(exported[slug]).sum())


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        export()
