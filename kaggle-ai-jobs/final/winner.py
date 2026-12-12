"""Inference from the final ai notebook."""
import numpy as np
from scipy.special import expit
from scipy.spatial.distance import cdist
from scipy.linalg import solve_triangular

FEATURES = [f"f{i:02d}" for i in range(1, 51)]
NUMERIC = [f for f in FEATURES if f != "f49"]
COMPONENTS = (8, 16, 24)


def dense_features(bundle, frame):
    raw = frame[NUMERIC]
    numeric = bundle["scale"].transform(bundle["fill"].transform(raw))
    interests = bundle["categories"].transform(frame[["f49"]])
    missing = raw.isna().mean(axis=1).to_numpy()[:, None]
    return np.column_stack((np.clip(numeric, -5, 5), 1.5 * interests, 3 * missing))


def coordinates(bundle, dense):
    return bundle["pca"].transform(dense) / bundle["pca"].explained_variance_ ** .33


def reference_scores(bundle, frame):
    gp = bundle["gp"].predict_proba(frame[FEATURES])[:, 1]
    latent = coordinates(bundle, dense_features(bundle, frame))
    qda = np.mean([expit(m.decision_function(latent[:, :n]) / 2.5)
                   for n, m in zip(COMPONENTS, bundle["qda"])], axis=0)
    svm = bundle["svm"].predict_proba(latent)[:, 1]
    return .55 * gp + .45 * qda, .45 * gp + .55 * svm


def focus_design(bundle, frame, weights):
    raw = frame[NUMERIC]
    z = bundle['scale'].transform(bundle['fill'].transform(raw))
    oh = bundle['categories'].transform(frame[['f49']])
    return np.column_stack((np.clip(z, -3, 3) * weights, 1.25 * oh, raw.isna().mean(axis=1)))


def kernel(a, b, scale):
    d = cdist(a, b) * (np.sqrt(3) / (.86 * scale))
    return 5 * (1 + d) * np.exp(-d) + .028 * a @ b.T + .2


def extra_scores(bundle, frame):
    m = bundle['extra']
    z = (focus_design(bundle, frame, m['weights']) - m['center']) @ m['transform']
    k = kernel(m['z'], z, m['scale'])
    v = solve_triangular(m['lower'], m['w'][:, None] * k, lower=True)
    prior_diag = 5.2 + .028 * (z*z).sum(axis=1)
    variance = np.maximum(0., prior_diag - (v*v).sum(axis=0))
    return expit((k.T @ m['alpha']) / np.sqrt(1 + np.pi/8 * variance))


def scores(bundle, frame):
    qda, svm = reference_scores(bundle, frame)
    extra = extra_scores(bundle, frame)
    mix = np.average([qda, svm, extra], axis=0, weights=bundle['mix_weights'])
    return {'GP + QDA': qda, 'GP + SVM': svm, 'Winner mix': mix}
