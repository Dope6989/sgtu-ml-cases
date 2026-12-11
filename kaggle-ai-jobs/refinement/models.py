"""Модели профессий с тематическими признаками и частичным объединением групп."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import DotProduct, Kernel, Matern
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, SplineTransformer, StandardScaler
from sklearn.compose import ColumnTransformer

FEATURES = [f"f{i:02d}" for i in range(1, 51)]
NUMERIC = [f for f in FEATURES if f != "f49"]
GROUPS = (
    (2, 3, 5, 7, 13, 16, 17, 18, 25, 28, 32, 40, 43, 48),
    (4, 6, 8, 9, 10, 12, 14, 19, 20, 23, 27, 29, 30, 33, 34, 36, 38, 39),
    (1, 22, 37, 42, 45, 46, 50),
    (11, 15, 21, 24, 26, 31, 35, 41, 44, 47),
)
BLOCKS = tuple(tuple(NUMERIC.index(f"f{i:02d}") for i in group) for group in GROUPS)
assert set(index for block in BLOCKS for index in block) == set(range(len(NUMERIC)))
BASELINE = "Гауссовский процесс v7"
BASE_THRESHOLD = .49


def baseline():
    """Точное воспроизведение отправки с публичным 0,88577."""
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                  StandardScaler()), NUMERIC),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["f49"]),
    ])
    kernel = .026 * DotProduct(sigma_0=.5) + 4. * Matern(length_scale=np.sqrt(54) * .52, nu=1.5)
    return make_pipeline(preprocess, GaussianProcessClassifier(
        kernel=kernel, optimizer=None, max_iter_predict=120, random_state=42, warm_start=False
    ))


class OccupationFeatures(TransformerMixin, BaseEstimator):
    def __init__(self, *, rank_weight=0., learn_relevance=False):
        self.rank_weight = rank_weight
        self.learn_relevance = learn_relevance

    def fit(self, x, y=None):
        self.imputer_ = SimpleImputer(strategy="median")
        data = self.imputer_.fit_transform(x[NUMERIC])
        self.scaler_ = StandardScaler().fit(data)
        if self.rank_weight:
            self.ranks_ = QuantileTransformer(n_quantiles=128, output_distribution="normal",
                                              random_state=42).fit(data)
        variable = self._numeric(data)
        self.weights_ = np.ones(len(NUMERIC))
        if self.learn_relevance:
            model = RidgeClassifier(alpha=55).fit(variable, y)
            magnitudes = np.abs(model.coef_[0])
            strength = magnitudes / (np.mean(magnitudes) + 1e-12)
            self.weights_ = np.sqrt(np.clip(.53 + .47 * strength, .53, 2.8))
        return self

    def _numeric(self, values):
        standard = np.clip(self.scaler_.transform(values), -5, 5)
        if self.rank_weight:
            ranks = np.clip(self.ranks_.transform(values), -3.2, 3.2)
            return (1 - self.rank_weight) * standard + self.rank_weight * ranks
        return standard

    def transform(self, x):
        raw = x[NUMERIC]
        dense = self._numeric(self.imputer_.transform(raw)) * self.weights_
        category = pd_codes(x["f49"].fillna(0).to_numpy())
        flags = np.eye(7)[category]
        missing = raw.isna().mean(axis=1).to_numpy()[:, None]
        return np.column_stack((dense, flags, missing))


def pd_codes(values):
    codes = np.asarray(values, dtype=int)
    if np.any((codes < 0) | (codes > 6)) or np.any(codes != values):
        raise ValueError("Коды RIASEC должны быть целыми числами от 0 до 6.")
    return codes


class OccupationKernel(Kernel):
    """Суммарное ядро Matérn с взаимодействием признаков и RIASEC."""

    def __init__(self, scale=1., category_mix=.3, additive=.4):
        self.scale = scale
        self.category_mix = category_mix
        self.additive = additive

    @staticmethod
    def _matern(x, y, scale):
        distance = np.sqrt(np.maximum(0, euclidean_distances(x, y, squared=True)))
        distance *= np.sqrt(3 / x.shape[1]) / scale
        return (1 + distance) * np.exp(-distance)

    def __call__(self, X, Y=None, eval_gradient=False):
        if eval_gradient and Y is not None:
            raise ValueError("Градиент ядра задан только для X.")
        symmetric = Y is None
        Y = X if symmetric else Y
        size = len(NUMERIC)
        a, b = X[:, :size], Y[:, :size]
        interest = X[:, size:-1] @ Y[:, size:-1].T
        shared_missing = np.exp(-4 * (X[:, -1:] - Y[:, -1]) ** 2)
        global_similarity = self._matern(a, b, self.scale)
        context = 1 - self.category_mix + self.category_mix * interest
        grouped = sum(self._matern(a[:, group], b[:, group], self.scale) for group in BLOCKS) / len(BLOCKS)
        kernel = (
            6. * ((1 - self.additive) * global_similarity * context + self.additive * grouped)
            + .70 * interest
            + .023 * (a @ b.T)
            + .25 * shared_missing
            + .18
        )
        if eval_gradient:
            return kernel, np.empty((*kernel.shape, 0))
        return kernel

    def diag(self, X):
        return 7.13 + .023 * np.einsum("ij,ij->i", X[:, :len(NUMERIC)], X[:, :len(NUMERIC)])

    def is_stationary(self):
        return False


class PartialPooling(ClassifierMixin, BaseEstimator):
    """Регуляризованные отклонения эффектов по типу профессиональных интересов."""

    def __init__(self, *, version="spline", strength=.3):
        self.version = version
        self.strength = strength

    def _design(self, x, *, target=None):
        n = len(NUMERIC)
        main, interests = x[:, :n], x[:, n:-1]
        if self.version == "pls":
            if target is not None:
                self.pls_ = make_pipeline(PLSRegression(n_components=6, scale=False))
                self.pls_.fit(main, target)
                self.scaler_ = StandardScaler().fit(self.pls_.transform(main))
            latent = np.clip(self.scaler_.transform(self.pls_.transform(main)), -5, 5)
            conditional = (latent[:, :, None] * interests[:, None, :]).reshape(len(x), -1)
            return np.column_stack((latent, interests, latent ** 2 * .18, conditional * .45, x[:, -1]))
        if target is not None:
            # 18 признаков выбираются по коэффициентам Ridge на тренировочной части.
            fit = RidgeClassifier(alpha=60).fit(main, target)
            self.selected_ = np.sort(np.argsort(np.abs(fit.coef_[0]))[-18:])
            self.splines_ = SplineTransformer(n_knots=4, degree=2, include_bias=False).fit(main[:, self.selected_])
        selected = main[:, self.selected_]
        nonlinear = self.splines_.transform(selected)
        conditional = (selected[:, :, None] * interests[:, None, :]).reshape(len(x), -1)
        return np.column_stack((x, nonlinear * .8, conditional * .43))

    def fit(self, X, y):
        features = self._design(X, target=y)
        self.model_ = LogisticRegression(C=self.strength, max_iter=1600, random_state=42).fit(features, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(self._design(X))

    def predict(self, X):
        return self.model_.predict(self._design(X))


def grouped_gp(scale, category_mix, additive, *, rank_weight=0., relevance=False):
    return make_pipeline(
        OccupationFeatures(rank_weight=rank_weight, learn_relevance=relevance),
        GaussianProcessClassifier(
            kernel=OccupationKernel(scale=scale, category_mix=category_mix, additive=additive),
            optimizer=None, max_iter_predict=120, random_state=42,
        ),
    )


def candidates():
    return {
        BASELINE: baseline,
        "Групповое ядро и RIASEC": lambda: grouped_gp(.65, .34, .34),
        "Групповое ядро, обучаемая важность": lambda: grouped_gp(.65, .34, .34, relevance=True),
        "Групповое ядро, ранговые признаки": lambda: grouped_gp(.68, .34, .34, rank_weight=.38, relevance=True),
        "Групповое ядро, сильнее учёт RIASEC": lambda: grouped_gp(.66, .64, .29, relevance=True),
        "Логистическая модель с частичным объединением групп": lambda: make_pipeline(
            OccupationFeatures(), PartialPooling(strength=.21)
        ),
        "PLS с частичным объединением групп": lambda: make_pipeline(
            OccupationFeatures(rank_weight=.2), PartialPooling(version="pls", strength=.15)
        ),
    }


BLENDS = {
    "Ансамбль v7 и ядра с обучаемой важностью": {BASELINE: .55, "Групповое ядро, обучаемая важность": .45},
    "Ансамбль v7 и модели с частичным объединением": {
        BASELINE: .55, "Логистическая модель с частичным объединением групп": .45
    },
    "Ансамбль v7, группового ядра и PLS": {
        BASELINE: .50, "Групповое ядро, обучаемая важность": .30, "PLS с частичным объединением групп": .20
    },
}
