
"""Experiment 1: TF-IDF + Logistic Regression baseline.

Extract character-level TF-IDF features, train independent
Logistic Regression classifiers for each label, select the
regularization parameter using tuning Macro F1, and evaluate
the models across predefined cross-validation folds.
"""

import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from common import (
    LABELS,
    SEEDS,
    best_thresholds,
    get_config,
    load_data,
    save_predictions,
    swap_pairs,
    write_json,
)


def fit(X, Y, train, C):
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        min_df=2,
        sublinear_tf=True,
    )

    features = vectorizer.fit_transform(X[train])
    models = []

    for j in range(len(LABELS)):
        y = Y[train, j].astype(int)

        if len(set(y)) < 2:
            models.append(None)
            continue

        model = LogisticRegression(
            C=C,
            max_iter=2000,
            class_weight="balanced",
        )

        model.fit(features, y)
        models.append(model)

    def predict(texts):
        if len(texts) == 0:
            return np.zeros((0, len(LABELS)))

        features = vectorizer.transform(texts)

        return np.column_stack([
            model.predict_proba(features)[:, 1]
            if model is not None
            else np.zeros(len(texts))
            for model in models
        ])

    return predict


def main():
    cfg, out = get_config()
    X, Y, splits = load_data()

    dev = splits["dev"]
    tuning = splits["tuning"]

    scores = {}

    for C in cfg["C_values"]:
        predict = fit(X, Y, dev, C)
        probabilities = predict(X[tuning])
        predictions = probabilities >= 0.5

        scores[C] = f1_score(
            Y[tuning],
            predictions,
            average="macro",
            zero_division=0,
        )

    best_C = max(scores, key=scores.get)

    write_json(
        out / "best_params.json",
        {
            "C": best_C,
            "tuning_macro_f1": scores[best_C],
        },
    )

    print("Best C:", best_C)

    pairs = swap_pairs()

    for fold_index, fold in enumerate(splits["folds"]):
        predict = fit(
            X,
            Y,
            fold["train"],
            best_C,
        )

        validation_probabilities = predict(X[fold["val"]])

        thresholds = best_thresholds(
            Y[fold["val"]],
            validation_probabilities,
        )

        test_probabilities = predict(X[fold["test"]])

        pair_a_probabilities = predict(
            [pair["a"] for pair in pairs]
        )

        pair_b_probabilities = predict(
            [pair["b"] for pair in pairs]
        )

        save_predictions(
            out,
            fold_index,
            SEEDS[0],
            fold["test"],
            Y[fold["test"]],
            test_probabilities,
            thresholds,
            pair_a_probabilities,
            pair_b_probabilities,
        )

        print("Fold", fold_index, "done")


if __name__ == "__main__":
    main()
