"""Альтернативные модели для классификации риска прекращения обучения."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, ndtr
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, StandardScaler

from features import BINARY_FEATURES, CATEGORICAL_FEATURES
from train import CONTINUOUS_FEATURES, make_logistic

BASELINE = "Отправленная логистическая регрессия"
SEEDS = (42, 137, 263)
BASELINE_THRESHOLD = .43
BLEND_WEIGHTS = {BASELINE: .55, "Пробит с шумом меток": .25, "Нейросеть MLP": .20}


class BinaryResponse(ClassifierMixin, BaseEstimator):
    """Модель бинарного отклика с двумя вероятностями смены метки."""

    def __init__(self, *, distribution="normal", label_noise=False):
        self.distribution = distribution
        self.label_noise = label_noise

    def _link(self, z):
        if self.distribution == "normal":
            return ndtr(z), np.exp(-z ** 2 / 2) / np.sqrt(2 * np.pi)
        probability = expit(z)
        return probability, probability * (1 - probability)

    def fit(self, x, y):
        y = np.asarray(y, dtype=float)
        design = np.column_stack((np.ones(len(x)), np.asarray(x)))
        initial_model = LogisticRegression(C=1, max_iter=1000).fit(x, y)
        initial = np.r_[initial_model.intercept_, initial_model.coef_[0]]
        if self.distribution == "normal":
            initial /= 1.65
        n = len(y)
        reg = 0.00015

        def objective(parameters):
            coefficients = parameters[:design.shape[1]]
            false_positive, false_negative = parameters[-2:] if self.label_noise else (0., 0.)
            latent, derivative = self._link(design @ coefficients)
            signal = 1 - false_positive - false_negative
            probability = np.clip(false_positive + signal * latent, 1e-12, 1 - 1e-12)
            loss = -np.mean(y * np.log(probability) + (1 - y) * np.log1p(-probability))
            loss += reg * np.sum(coefficients[1:] ** 2) / 2
            factor = (probability - y) / (probability * (1 - probability))
            gradient = design.T @ (factor * signal * derivative) / n
            gradient[1:] += reg * coefficients[1:]
            if self.label_noise:
                flip_gradient = np.array([np.mean(factor * (1 - latent)), -np.mean(factor * latent)])
                loss += .02 * (false_positive ** 2 + false_negative ** 2)
                gradient = np.r_[gradient, flip_gradient + .04 * parameters[-2:]]
            return loss, gradient

        bounds = None
        starting_points = [initial]
        if self.label_noise:
            bounds = [(None, None)] * len(initial) + [(0., .15), (0., .15)]
            starting_points = [np.r_[initial, a, b] for a, b in ((.002, .002), (.02, .06))]
        fit_results = [
            minimize(objective, start, jac=True, method="L-BFGS-B", bounds=bounds,
                     options={"maxiter": 300, "ftol": 1e-11, "gtol": 1e-7})
            for start in starting_points
        ]
        converged = [result for result in fit_results if result.success and np.isfinite(result.fun)]
        if not converged:
            raise RuntimeError(f"Модель бинарного отклика не сошлась: {fit_results[0].message}")
        fitted = min(converged, key=lambda result: result.fun).x
        self.coef_ = fitted[:design.shape[1]]
        self.noise_rates_ = fitted[-2:] if self.label_noise else np.zeros(2)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, x):
        probability, _ = self._link(self.coef_[0] + np.asarray(x) @ self.coef_[1:])
        fp, fn = self.noise_rates_
        risk = fp + (1 - fp - fn) * probability
        return np.column_stack((1 - risk, risk))

    def predict(self, x):
        return (self.predict_proba(x)[:, 1] >= .5).astype(int)


def pipeline(estimator, *, quantile=False):
    numeric = (QuantileTransformer(n_quantiles=256, output_distribution="normal", random_state=42)
               if quantile else StandardScaler())
    preprocessing = ColumnTransformer([
        ("numeric", numeric, CONTINUOUS_FEATURES),
        ("binary", "passthrough", BINARY_FEATURES),
        ("category", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
         CATEGORICAL_FEATURES),
    ])
    return make_pipeline(preprocessing, estimator)


def candidates():
    return {
        BASELINE: make_logistic,
        "Дискриминантный анализ LDA": lambda: pipeline(
            LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        ),
        "Дискриминантный анализ QDA": lambda: pipeline(
            QuadraticDiscriminantAnalysis(reg_param=.35)
        ),
        "QDA с ранговым преобразованием": lambda: pipeline(
            QuadraticDiscriminantAnalysis(reg_param=.35), quantile=True
        ),
        "Пробит": lambda: pipeline(BinaryResponse()),
        "Пробит с шумом меток": lambda: pipeline(BinaryResponse(label_noise=True)),
        "Логит с шумом меток": lambda: pipeline(BinaryResponse(distribution="logistic", label_noise=True)),
        "Нейросеть MLP": lambda: pipeline(MLPClassifier(
            hidden_layer_sizes=(32, 12), activation="tanh", alpha=.1, early_stopping=True,
            validation_fraction=.10, max_iter=300, n_iter_no_change=22, random_state=42,
        )),
    }
