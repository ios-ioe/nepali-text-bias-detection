
"""Experiments 2-6: Train models across 5 folds and 3 random seeds.
We used best Hyperparameters selected by the Optuna
"""

import json
import time

import torch

from common import (
    SEEDS,
    best_thresholds,
    get_config,
    load_data,
    save_predictions,
    swap_pairs,
    write_json,
)

from model import Run


def main():
    cfg, out = get_config()
    X, Y, splits = load_data()

    params_file = out / "best_params.json"

    if not params_file.exists():
        raise SystemExit("Run tune.py for this experiment first.")

    params = json.loads(params_file.read_text())
    pairs = swap_pairs()

    for fold_index, fold in enumerate(splits["folds"]):
        train_indices = fold["train"]
        val_indices = fold["val"]
        test_indices = fold["test"]

        for seed in SEEDS:
            prediction_file = (
                out / "predictions" / f"fold{fold_index}_seed{seed}.json"
            )

            if prediction_file.exists():
                continue

            print(
                f"--- {cfg['name']} "
                f"fold {fold_index} seed {seed}"
            )

            start_time = time.time()

            run = Run(
                cfg,
                params,
                seed,
                X[train_indices],
                Y[train_indices],
                X[val_indices],
                Y[val_indices],
                out / "work",
            )

            training_seconds = time.time() - start_time

            val_probabilities = run.predict(X[val_indices])

            thresholds = best_thresholds(
                Y[val_indices],
                val_probabilities,
            )

            write_json(
                out / "logs" / f"fold{fold_index}_seed{seed}.json",
                {
                    "seconds": training_seconds,
                    "trainable_parameters": run.trainable,
                    "history": run.history,
                },
            )

            test_probabilities = run.predict(X[test_indices])

            pair_a_probabilities = run.predict(
                [pair["a"] for pair in pairs]
            )

            pair_b_probabilities = run.predict(
                [pair["b"] for pair in pairs]
            )

            save_predictions(
                out,
                fold_index,
                seed,
                test_indices,
                Y[test_indices],
                test_probabilities,
                thresholds,
                pair_a_probabilities,
                pair_b_probabilities,
            )

            del run
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
