
"""Settings and helpers shared by every experiment."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import f1_score


ROOT = Path(__file__).resolve().parents[1]

LABELS = [
    "gender",
    "regional",
    "caste",
    "religion",
    "appearance",
    "socialstatus",
    "ambiguity",
    "political",
    "age",
    "disability",
]

SPLIT_SEED = 42
SEEDS = [42, 43, 44]

N_FOLDS = 5

TUNING_FRACTION = 0.1   # held out for hyperparameter search, never tested
VAL_FRACTION = 0.1      # of each training fold: early stopping and thresholds


def get_config():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        required=True,
        help="experiments/<name>/config.yaml"
    )

    cfg = yaml.safe_load(
        open(parser.parse_args().config, encoding="utf-8")
    )

    out = ROOT / "outputs" / cfg["name"]

    (out / "predictions").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)

    return cfg, out


def read_jsonl(path):
    with open(path, encoding="utf-8-sig") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=1),
        encoding="utf-8"
    )

    tmp.replace(path)


def load_data():
    """Returns texts, label matrix and the fixed splits."""

    rows = read_jsonl(ROOT / "data/processed/dataset.jsonl")

    X = np.array(
        [r["text"] for r in rows],
        dtype=object
    )

    Y = np.array(
        [[r[k] for k in LABELS] for r in rows],
        dtype=np.float32
    )

    splits = json.loads(
        (ROOT / "data/splits/splits.json").read_text()
    )

    return X, Y, splits


def swap_pairs():
    path = ROOT / "data/swap_pairs.jsonl"
    return read_jsonl(path) if path.exists() else []


def best_thresholds(y, prob):
    grid = np.arange(0.1, 0.91, 0.05)

    return [
        float(
            grid[
                np.argmax([
                    f1_score(
                        y[:, j],
                        prob[:, j] >= t,
                        zero_division=0
                    )
                    for t in grid
                ])
            ]
        )
        if y[:, j].sum()
        else 0.5
        for j in range(y.shape[1])
    ]


def save_predictions(
    out,
    fold,
    seed,
    test_idx,
    y_test,
    prob,
    thresholds,
    swap_a,
    swap_b
):
    write_json(
        out / "predictions" / f"fold{fold}_seed{seed}.json",
        {
            "index": [int(i) for i in test_idx],
            "y": y_test.tolist(),
            "prob": prob.tolist(),
            "thresholds": thresholds,
            "swap_a": swap_a.tolist(),
            "swap_b": swap_b.tolist()
        }
    )


def load_predictions(exp_dir):
    """{seed: (y, prob, tuned_prediction)} pooled over folds, rows in a fixed order."""

    by_seed = {}

    for path in sorted(
        (exp_dir / "predictions").glob("fold*_seed*.json")
    ):
        seed = int(path.stem.split("seed")[1])
        by_seed.setdefault(seed, []).append(
            json.loads(path.read_text())
        )

    result = {}

    for seed, parts in by_seed.items():
        if len(parts) != N_FOLDS:
            raise SystemExit(
                f"{exp_dir.name}: seed {seed} has "
                f"{len(parts)}/{N_FOLDS} folds. Finish training."
            )

        index = np.concatenate(
            [p["index"] for p in parts]
        )

        order = np.argsort(index)

        y = np.concatenate(
            [p["y"] for p in parts]
        )[order].astype(int)

        prob = np.concatenate(
            [p["prob"] for p in parts]
        )[order]

        pred = np.concatenate([
            np.array(p["prob"]) >= np.array(p["thresholds"])
            for p in parts
        ])[order]

        result[seed] = (
            y,
            prob,
            pred.astype(int)
        )

    return result
