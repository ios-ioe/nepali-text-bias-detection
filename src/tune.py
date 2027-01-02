"""Tune hyperparameters for Experiments 2-6 using Optuna.

Train models on the development set and evaluate them on the
held-out tuning set.

Save the outputs in the experiment's output directory:
- logs/optuna.db: Optuna study database (supports resuming).
- logs/trials.csv: Results of all optimization trials.
- best_params.json: Best hyperparameters and tuning Macro F1 score.
- work/: Temporary model training files.
"""

import optuna
import torch

from common import (
    get_config,
    load_data,
    write_json,
)

from model import Run


def main():
    cfg, out = get_config()
    X, Y, splits = load_data()

    dev_indices = splits["dev"]
    tuning_indices = splits["tuning"]

    def objective(trial):
        params = {
            "lr": trial.suggest_float(
                "lr",
                float(cfg["lr_min"]),
                float(cfg["lr_max"]),
                log=True,
            ),
            "batch": trial.suggest_categorical(
                "batch", [8, 16, 32]
            ),
            "weight_decay": trial.suggest_categorical(
                "weight_decay", [0.0, 0.01, 0.1]
            ),
            "warmup": trial.suggest_categorical(
                "warmup", [0.0, 0.1]
            ),
            "dropout": trial.suggest_categorical(
                "dropout", [0.1, 0.2, 0.3]
            ),
        }

        run = Run(
            cfg,
            params,
            42,
            X[dev_indices],
            Y[dev_indices],
            X[tuning_indices],
            Y[tuning_indices],
            out / "work",
        )

        score = run.best_score

        del run
        torch.cuda.empty_cache()

        return score

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        study_name=cfg["name"],
        storage=f"sqlite:///{out / 'logs' / 'optuna.db'}",
        load_if_exists=True,
    )

    completed_trials = sum(
        trial.state == optuna.trial.TrialState.COMPLETE
        for trial in study.trials
    )

    remaining_trials = max(
        0,
        cfg["n_trials"] - completed_trials,
    )

    study.optimize(
        objective,
        n_trials=remaining_trials,
    )

    study.trials_dataframe().to_csv(
        out / "logs" / "trials.csv",
        index=False,
    )

    best_params = {
        **study.best_params,
        "tuning_macro_f1": study.best_value,
    }

    write_json(
        out / "best_params.json",
        best_params,
    )

    print("Best:", study.best_params, study.best_value)


if __name__ == "__main__":
    main()