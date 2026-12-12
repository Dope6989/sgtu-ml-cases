"""Inference for the four components of student_blend, without training data."""
import numpy as np
import pandas as pd
from scipy.special import expit


def predict_risk(bundle, rows):
    probabilities = np.zeros(len(rows))
    for weight, model in bundle['members']:
        if hasattr(model, 'predict_proba'):
            probabilities += weight * model.predict_proba(rows)[:, 1]
            continue
        kind, loss, scaler, coefficients = model
        if kind not in ('log', 'prior') or loss not in ('brier', 'logit'):
            raise ValueError("Unsupported student model")
        # Match the training schema even when only one category occurs in a request.
        data = pd.get_dummies(rows, dtype=float)
        data['lms_logins_week'] = np.log1p(data.lms_logins_week)
        z = scaler.transform(data.reindex(columns=scaler.feature_names_in_, fill_value=0))
        probabilities += weight * expit(z @ coefficients[1:] + coefficients[0])
    return probabilities
