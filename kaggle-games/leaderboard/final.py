"""Inference for final game, using the trained v7 members on new profiles."""
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from . import v7

USD, EUR, GBP = "Цена в долларах", "Цена в евро", "Цена в фунтах"
YEAR, LANG = "Год выпуска", "Количество поддерживаемых языков"
WISHLIST, TRAILER = "Добавления в список желаемого (тыс.)", "Просмотры трейлера (тыс.)"
GROUPS = ["Жанр", "Игровой движок"]
LIMITS = {
    YEAR: (1990, 2100),
    "Размер команды": (1, 5000),
    USD: (0, 300),
    LANG: (1, 120),
    "Размер игры (ГБ)": (0, 500),
    WISHLIST: (0, 100000),
    TRAILER: (0, 1000000),
    "Бюджет издателя (тыс.)": (0, 1000000),
}

def prepare(frame):
    features = frame.drop(
        columns=["id", "target", "Название игры", "Платформа", EUR, GBP], errors="ignore",
    ).copy()
    for column, (low, high) in LIMITS.items():
        valid = features[column].where(features[column].between(low, high))
        features[column] = valid if column in (YEAR, LANG) else np.log1p(valid)
    for column in GROUPS:
        features[column] = features[column].astype(object).fillna("Неизвестно").astype(str)
    return features



def corrections(bundle, raw, logged):
    # Only missing interest features can change when a different imputer is used.
    changes = []
    for member, models, *_ in bundle["members"]:
        original = v7.member_logits(raw, logged, member)
        delta = {}
        for name, replacements in models.items():
            variant = {**member, "interest_models": replacements}
            delta[name] = v7.member_logits(raw, logged, variant) - original
        for prefix, keys in [("", ("q1", "q3", "md32", "q7", "q9")),
                             ("j", ("jQ1", "jQ3", "u12", "jQ7", "jQ9"))]:
            estimates = np.stack([original + delta[key] for key in keys])
            delta[prefix + "spread"] = estimates.std(axis=0)
            if not prefix:
                delta["qmean"] = estimates.mean(axis=0) - original
        changes.append(delta)
    result = {k: np.mean([d[k] for d in changes], axis=0) for k in changes[0]}
    adjustment = 2 * result["md32"] + 3.5 * result["u12"] + .5 * result["mdzero"] - .1 * result["Q"]
    for key, limit in [("soft15", 1.5), ("soft20", 2.)]:
        result[key] = limit * np.tanh(adjustment / limit) - adjustment
    return result


def predict(bundle, profiles, reference=None):
    if "base" not in bundle:
        return v7.predict(bundle, profiles)
    base = bundle["base"]
    frame = profiles.reset_index(drop=True).reindex(columns=base["input_columns"])
    raw = frame.rename(columns=base["input_columns"]).reindex(columns=v7.RAW_COLUMNS)
    logged = v7.input_features(raw)
    with threadpool_limits(limits=2):
        matrix = bundle["encoder"].transform(prepare(frame))
        scores = {k: tree.decision_function(matrix) for k, tree in bundle["trees"].items()}
        if reference is None:
            v = np.mean([v7.member_logits(raw, logged, m) for m in base["members"]], axis=0)
        else:
            # Offline comparison with the notebook uses the team's original v7 CSV.
            v = logit(reference.set_index("id").loc[frame.id, "target"].clip(1e-8, 1-1e-8).to_numpy())
        scores["A"] = .8 * v - .1 * scores["H"] + .1 * scores["S"] + .2 * scores["B"]
        missing = logged[["wishlist", "trailer"]].isna().any(axis=1)
        weights = bundle["weights"][bundle["best"]]
        if missing.any():
            for key, values in corrections(bundle, raw.loc[missing], logged.loc[missing]).items():
                if key in weights:
                    scores[key] = np.zeros(len(frame))
                    scores[key][missing] = values
        return expit(sum(weight * scores[key] for key, weight in weights.items()
                         if missing.any() or key in scores))
