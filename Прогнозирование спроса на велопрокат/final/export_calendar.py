"""Prepare fixed calendar inputs for the API, without shipping training labels."""

import hashlib
import bike_final as f
from bike_rhythm import rhythm_inputs
from bike_special import special_inputs
import joblib


def export():
    model_path = f.root / "model.joblib"
    models = joblib.load(model_path)["models"]
    inputs = {
        "nn0": f.build(0),
        "nn1": f.build(1),
        "spec0": special_inputs(0),
        "spec2": special_inputs(2),
        "rhythm": rhythm_inputs(),
    }
    calendar = f.weather.join(f.b.analog_features(f.weather.loc[f.known], f.y[f.known], f.weather))
    # Store only the time-dependent additive terms for the fixed 365-day grid.
    # Trees and neural networks run on demand when a day is requested.
    for key in ("gam2", "gam3"):
        calendar[key] = f.predict_gam(models[key])
    dynamic = f.predict_gam(models["dynamic2"], f.dynamic_design(2))
    calendar["boundary"] = f.neighbors(dynamic, f.known) ** f.np.where(f.off, 0.45, 1.10)
    artifact = dict(
        calendar=calendar,
        inputs=inputs,
        rain_weights=f.rain_weights,
        sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
    )
    joblib.dump(artifact, f.root / "calendar.joblib", compress=3)
    print("Calendar", len(calendar), "bytes", (f.root / "calendar.joblib").stat().st_size)


if __name__ == "__main__":
    with f.threadpool_limits(1):
        export()
