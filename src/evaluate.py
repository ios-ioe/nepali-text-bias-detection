
"""Evaluate all completed experiments across multiple random seeds.

Calculate Macro F1, Macro F1 at threshold 0.5, Micro F1, and
Macro Average Precision (AP). Evaluate precision, recall, F1-score,
and support for each individual label. Aggregate results across
seeds using mean and standard deviation, then save overall and
per-label evaluation results as CSV files.

"""
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_fscore_support,
)

from common import LABELS, ROOT, load_predictions


def calculate_metrics(y_true, probabilities, predictions):
    has_positive = y_true.sum(axis=0) > 0

    return {
        "macro_f1": f1_score(
            y_true, predictions,
            average="macro",
            zero_division=0,
        ),
        "macro_f1_at_0.5": f1_score(
            y_true, probabilities >= 0.5,
            average="macro",
            zero_division=0,
        ),
        "micro_f1": f1_score(
            y_true, predictions,
            average="micro",
            zero_division=0,
        ),
        "macro_ap": average_precision_score(
            y_true[:, has_positive],
            probabilities[:, has_positive],
            average="macro",
        ),
    }


def calculate_per_label_metrics(y_true, predictions):
    return np.array(
        precision_recall_fscore_support(
            y_true,
            predictions,
            average=None,
            zero_division=0,
        )
    )


def summarize_experiment(experiment, runs):
    scores = []
    per_label_metrics = []

    for y_true, probabilities, predictions in runs.values():
        scores.append(
            calculate_metrics(y_true, probabilities, predictions)
        )

        per_label_metrics.append(
            calculate_per_label_metrics(y_true, predictions)
        )

    summary = {
        "experiment": experiment.name,
        "seeds": len(runs),
    }

    for metric in scores[0]:
        values = [score[metric] for score in scores]

        summary[metric] = np.mean(values)
        summary[f"{metric}_std"] = (
            np.std(values, ddof=1) if len(values) > 1 else 0.0
        )

    precision, recall, f1, support = np.mean(
        per_label_metrics,
        axis=0,
    )

    label_results = [
        {
            "experiment": experiment.name,
            "label": label,
            "precision": precision[index],
            "recall": recall[index],
            "f1": f1[index],
            "support": int(support[index]),
        }
        for index, label in enumerate(LABELS)
    ]

    return summary, label_results


def main():
    main_results = []
    label_results = []

    experiment_dirs = sorted(
        (ROOT / "outputs").glob("exp*")
    )

    for experiment in experiment_dirs:
        runs = load_predictions(experiment)

        if not runs:
            continue

        summary, per_label = summarize_experiment(
            experiment,
            runs,
        )

        main_results.append(summary)
        label_results.extend(per_label)

    if not main_results:
        raise SystemExit("No finished experiments found.")

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    main_table = pd.DataFrame(main_results)
    label_table = pd.DataFrame(label_results)

    main_table.to_csv(
        results_dir / "main_results.csv",
        index=False,
    )

    label_table.to_csv(
        results_dir / "per_label_results.csv",
        index=False,
    )

    print(main_table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
