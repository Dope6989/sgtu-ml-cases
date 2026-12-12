"""Rebuild the reported development metrics. No test labels are used."""

from reproduce import root, default, threadpool_limits, np, pd

from sklearn.metrics import f1_score, recall_score, confusion_matrix


def student_cv():
    import student_final as st
    from sklearn.model_selection import StratifiedKFold

    weights, t = st.options[default]
    oof = {}
    for key in ["full", *weights]:
        count = 2 if key.startswith("mlp") else 5
        predictions = np.zeros((count, len(st.y)))
        for i in range(count):
            splitter = StratifiedKFold(6, shuffle=True, random_state=42 + 103 * i)
            for tr, va in splitter.split(st.X, st.y):
                model = st.fit_one(key, st.X.iloc[tr], st.y[tr])
                predictions[i, va] = st.predict(model, st.X.iloc[va])
        oof[key] = predictions.mean(0)
    rows = []
    for name, p, cutoff in [
        ("logistic", oof["full"], 0.43),
        ("mlp", oof["mlp42"], 0.425),
        (default, sum(v * oof[k] for k, v in weights.items()), t),
    ]:
        pred = p >= cutoff
        tn, fp, fn, tp = confusion_matrix(st.y, pred).ravel()
        rows.append(
            dict(
                model=name,
                threshold=cutoff,
                macro_f1=f1_score(st.y, pred, average="macro"),
                recall=recall_score(st.y, pred),
                tn=tn,
                fp=fp,
                fn=fn,
                tp=tp,
            )
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    with threadpool_limits(1):
        table = student_cv()
    print(table.to_string(index=False))
    table.to_csv(root / "validation_rebuilt.csv", index=False)
