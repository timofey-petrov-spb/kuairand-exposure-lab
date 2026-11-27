"""Compare two fixed boosting estimators on the existing chronological splits."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from rank import (
    BOOSTING,
    BOOTSTRAP_REPLICATES,
    RANDOM_SEED,
    coverage,
    log_losses,
    make_hist_gradient_boosting,
    metric_summary,
    read_inputs,
    split_exposures,
    user_bootstrap_interval,
)


CATBOOST = "catboost"
CATBOOST_PARAMETERS = {
    "iterations": 320,
    "depth": 6,
    "learning_rate": 0.075,
    "l2_leaf_reg": 3.0,
    "loss_function": "Logloss",
    "task_type": "CPU",
    "random_seed": RANDOM_SEED,
    "allow_writing_files": False,
    "verbose": False,
}


def compare(split, feature_columns, models):
    features = split[feature_columns]
    outcomes = split["clicked"].to_numpy(dtype=np.int8)
    predictions = {name: model.predict_proba(features)[:, 1] for name, model in models.items()}
    losses = {name: log_losses(outcomes, probabilities) for name, probabilities in predictions.items()}
    differences = losses[CATBOOST] - losses[BOOSTING]
    return {
        "coverage": coverage(split),
        "metrics": {
            name: metric_summary(outcomes, probabilities, losses[name])
            for name, probabilities in predictions.items()
        },
        "delta_log_loss_catboost_minus_hgb": float(differences.mean()),
        "delta_log_loss_95pct_user_bootstrap_interval": user_bootstrap_interval(
            split["user_id"].to_numpy(), differences
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--feature-columns", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()

    try:
        from catboost import CatBoostClassifier
    except ModuleNotFoundError as error:
        if error.name != "catboost":
            raise
        parser.exit(1, "Install the optional dependencies with pip install -r requirements-catboost.txt.\n")

    exposures, feature_columns = read_inputs(args.features, args.feature_columns)
    splits = split_exposures(exposures, feature_columns)
    train = splits["train"]
    models = {
        BOOSTING: make_hist_gradient_boosting(),
        CATBOOST: CatBoostClassifier(**CATBOOST_PARAMETERS, thread_count=args.threads),
    }
    train_features = train[feature_columns]
    train_outcomes = train["clicked"].to_numpy(dtype=np.int8)
    with threadpool_limits(limits=args.threads):
        for model in models.values():
            model.fit(train_features, train_outcomes)
        validation = compare(splits["validation"], feature_columns, models)
        retrospective = compare(splits["test"], feature_columns, models)
    report = {
        "protocol": {
            "primary_evaluation": "Original validation split; both estimators use fixed settings and train only on the original training split.",
            "secondary_evaluation": "Retrospective comparison on the previously evaluated May 5-8 test split, not a fresh holdout.",
            "primary_metric": "exposure-level log loss",
            "bootstrap_unit": "user",
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": RANDOM_SEED,
        },
        "versions": {name: version(name) for name in ("catboost", "scikit-learn")},
        "training_coverage": coverage(train),
        "model_features": feature_columns,
        "estimator_parameters": {name: model.get_params() for name, model in models.items()},
        "validation": validation,
        "retrospective_test": retrospective,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Validation log loss difference (CatBoost minus HGB):", validation["delta_log_loss_catboost_minus_hgb"])


if __name__ == "__main__":
    main()
