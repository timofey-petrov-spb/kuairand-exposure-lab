"""Evaluate binary response probabilities on randomized video exposures."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


SPLITS = ("train", "validation", "test")
KEY_COLUMNS = ("split", "user_id", "timestamp", "clicked")
BASELINE_COLUMN = "hist_ctr"
INPUT_COLUMNS = (*KEY_COLUMNS, BASELINE_COLUMN)
RESERVED_COLUMNS = set(INPUT_COLUMNS) | {
    "date", "hourmin", "time_ms", "event_id", "impression_id", "video_id", "item_id",
    "author_id", "is_rand", "position", "is_click", "is_like", "is_follow", "is_comment",
    "is_forward", "is_hate", "long_view", "play_time_ms", "profile_stay_time",
    "profile_stay_time_ms", "comment_stay_time", "comment_stay_time_ms", "is_profile_enter",
    "is_comment_enter", "is_collect", "duration_ms", "tab",
}
SUPPORT_FEATURES = {"item": "item_seen", "user": "user_log_n"}
USER_HISTORY_COLUMNS = ("user_ctr", "user_log_n", "user_tab_ctr", "user_tab_log_n")
BASELINE = "historical_item_ctr"
BOOSTING = "hist_gradient_boosting"
RANDOM_SEED = 42
BOOTSTRAP_REPLICATES = 1000
PROBABILITY_FLOOR = 1e-7


def validate_feature_columns(feature_columns):
    if not isinstance(feature_columns, (tuple, list)) or not all(
        isinstance(column, str) and column for column in feature_columns
    ):
        raise ValueError("Model features must be an explicit list of column names.")
    if not feature_columns or len(set(feature_columns)) != len(feature_columns):
        raise ValueError("Model features must be nonempty and unique.")
    reserved = RESERVED_COLUMNS.intersection(map(str.lower, feature_columns))
    if reserved:
        raise ValueError(f"Identifiers, split keys, and observed outcomes cannot be features: {sorted(reserved)}")


def split_exposures(exposures, feature_columns):
    validate_feature_columns(feature_columns)
    missing_columns = set((*INPUT_COLUMNS, *feature_columns)).difference(exposures.columns)
    if missing_columns:
        raise ValueError(f"Required columns missing: {sorted(missing_columns)}")
    if exposures[list(KEY_COLUMNS)].isna().any().any():
        raise ValueError("Split, user ID, timestamp, and outcome are required for every exposure.")
    if not exposures["clicked"].isin((0, 1)).all():
        raise ValueError("Outcome must be binary (0 or 1).")
    if not exposures[BASELINE_COLUMN].between(0, 1).all():
        raise ValueError("Historical item CTR must be a probability for every exposure.")
    for name in feature_columns:
        if not pd.api.types.is_numeric_dtype(exposures[name]) or np.isinf(exposures[name]).any():
            raise ValueError(f"{name} must contain numeric values or NaN, with no infinities.")
    for name in ("timestamp", "user_id"):
        if not pd.api.types.is_integer_dtype(exposures[name]):
            raise ValueError(f"{name} must be integer-valued; timestamps are milliseconds since Unix epoch.")
    if set(exposures["split"].unique()) != set(SPLITS):
        raise ValueError("Data must contain exactly the train, validation, and test splits.")

    splits = {name: exposures.loc[exposures["split"].eq(name)] for name in SPLITS}
    previous_end = None
    for name, split in splits.items():
        first_timestamp = split["timestamp"].min()
        if previous_end is not None and first_timestamp <= previous_end:
            raise ValueError(f"{name} timestamps must be strictly later than the previous split.")
        previous_end = split["timestamp"].max()
        if split["clicked"].nunique() != 2:
            raise ValueError(f"{name} must contain both positive and negative outcomes.")
    return splits


def coverage(exposures):
    rows = len(exposures)
    positives = int(exposures["clicked"].sum())
    users = int(exposures["user_id"].nunique())
    result = {
        "rows": rows,
        "users": users,
        "positive_rows": positives,
        "positive_rate": positives / rows if rows else None,
    }
    if rows:
        result["first_timestamp_utc"] = pd.Timestamp(
            exposures["timestamp"].min(), unit="ms", tz="UTC"
        ).isoformat()
        result["last_timestamp_utc"] = pd.Timestamp(
            exposures["timestamp"].max(), unit="ms", tz="UTC"
        ).isoformat()
    return result


def log_losses(outcomes, probabilities):
    probabilities = np.clip(probabilities, PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR)
    return np.where(outcomes == 1, -np.log(probabilities), -np.log1p(-probabilities))


def metric_summary(outcomes, probabilities, losses):
    if not len(outcomes):
        return {name: None for name in ("log_loss", "roc_auc", "average_precision", "brier_score")}
    both_classes = outcomes.min() != outcomes.max()
    return {
        "log_loss": float(losses.mean()),
        "roc_auc": float(roc_auc_score(outcomes, probabilities)) if both_classes else None,
        "average_precision": float(average_precision_score(outcomes, probabilities)) if both_classes else None,
        "brier_score": float(np.square(probabilities - outcomes).mean()),
    }


def user_bootstrap_interval(users, differences):
    """Resample paired losses by user while weighting each exposure equally."""
    _, by_user, counts = np.unique(users, return_inverse=True, return_counts=True)
    if len(counts) < 2:
        raise ValueError("At least two users are needed for a user bootstrap interval.")
    sums = np.bincount(by_user, weights=differences)
    rng = np.random.default_rng(RANDOM_SEED)
    replicates = np.empty(BOOTSTRAP_REPLICATES)
    for start in range(0, len(replicates), 32):
        stop = min(start + 32, len(replicates))
        indices = rng.integers(len(counts), size=(stop - start, len(counts)))
        replicates[start:stop] = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)
    return np.quantile(replicates, (0.025, 0.975)).tolist()


def make_hist_gradient_boosting():
    return HistGradientBoostingClassifier(
        learning_rate=0.08,
        max_iter=100,
        max_leaf_nodes=31,
        min_samples_leaf=100,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=RANDOM_SEED,
    )


def fitted_models(features, outcomes):
    models = {
        "logistic_regression": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(max_iter=300, random_state=RANDOM_SEED),
        ),
        BOOSTING: make_hist_gradient_boosting(),
    }
    for name, model in models.items():
        model.fit(features, outcomes)
        yield name, model


def measure_user_history(model, train, validation, feature_columns, full_losses):
    missing = set(USER_HISTORY_COLUMNS).difference(feature_columns)
    if missing:
        raise ValueError(f"User history analysis requires these columns: {sorted(missing)}")
    retained = [column for column in feature_columns if column not in USER_HISTORY_COLUMNS]
    outcomes = validation["clicked"].to_numpy(dtype=np.int8)
    without_users = clone(model).fit(train[retained], train["clicked"].to_numpy(dtype=np.int8))
    probabilities = without_users.predict_proba(validation[retained])[:, 1].astype(np.float64)
    reduced_losses = log_losses(outcomes, probabilities)
    differences = full_losses - reduced_losses
    return {
        "estimator": BOOSTING,
        "split": "validation",
        "rows": len(validation),
        "removed_columns": list(USER_HISTORY_COLUMNS),
        "full_log_loss": float(full_losses.mean()),
        "without_user_history_log_loss": float(reduced_losses.mean()),
        "delta_log_loss_full_minus_without": float(differences.mean()),
        "delta_log_loss_95pct_user_bootstrap_interval": user_bootstrap_interval(
            validation["user_id"].to_numpy(), differences
        ),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": RANDOM_SEED,
    }


def run(exposures, feature_columns, include_user_history_analysis=False):
    splits = split_exposures(exposures, feature_columns)
    train, validation, test = (splits[name] for name in SPLITS)
    feature_columns = list(feature_columns)
    validation_outcomes = validation["clicked"].to_numpy(dtype=np.int8)
    validation_baseline = validation[BASELINE_COLUMN].to_numpy(dtype=np.float64)
    validation_metrics = {
        BASELINE: metric_summary(
            validation_outcomes,
            validation_baseline,
            log_losses(validation_outcomes, validation_baseline),
        ),
    }

    train_features = train[feature_columns]
    validation_features = validation[feature_columns]
    best_model = None
    best_name = None
    best_loss = np.inf
    analysis = {}
    for name, model in fitted_models(train_features, train["clicked"].to_numpy(dtype=np.int8)):
        probabilities = model.predict_proba(validation_features)[:, 1].astype(np.float64)
        validation_losses = log_losses(validation_outcomes, probabilities)
        scores = metric_summary(validation_outcomes, probabilities, validation_losses)
        validation_metrics[name] = scores
        if include_user_history_analysis and name == BOOSTING:
            analysis["user_history_ablation"] = measure_user_history(
                model, train, validation, feature_columns, validation_losses
            )
        if scores["log_loss"] < best_loss:
            best_loss = scores["log_loss"]
            best_name = name
            best_model = model

    test_outcomes = test["clicked"].to_numpy(dtype=np.int8)
    test_predictions = {
        BASELINE: test[BASELINE_COLUMN].to_numpy(dtype=np.float64),
        best_name: best_model.predict_proba(test[feature_columns])[:, 1].astype(np.float64),
    }
    losses = {name: log_losses(test_outcomes, p) for name, p in test_predictions.items()}
    differences = losses[best_name] - losses[BASELINE]
    test_metrics = {
        name: metric_summary(test_outcomes, probabilities, losses[name])
        for name, probabilities in test_predictions.items()
    }

    support_metrics = {}
    for entity, count_feature in SUPPORT_FEATURES.items():
        if count_feature in feature_columns:
            counts = test[count_feature]
            if not counts.ge(0).all():
                raise ValueError(f"{count_feature} must contain nonnegative historical counts.")
            for label, mask in (("cold", counts.eq(0)), ("warm", counts.gt(0))):
                support_metrics[f"{entity}_{label}"] = {
                    "coverage": coverage(test.loc[mask]),
                    "metrics": {
                        name: metric_summary(test_outcomes[mask], p[mask], losses[name][mask])
                        for name, p in test_predictions.items()
                    },
                }

    return {
        "target": "logged is_click (click or valid play, depending on interface)",
        "primary_metric": "exposure-level log loss",
        "selection": "lowest validation log loss among models fitted on the training split",
        "baseline": "provided past-only historical item CTR with shrinkage",
        "model_features": feature_columns,
        "probability_floor_for_log_loss": PROBABILITY_FLOOR,
        "splits": {name: coverage(split) for name, split in splits.items()},
        "validation": validation_metrics,
        "selected_model": best_name,
        **analysis,
        "test": {
            "metrics": test_metrics,
            "delta_log_loss_model_minus_baseline": float(differences.mean()),
            "delta_log_loss_95pct_user_bootstrap_interval": user_bootstrap_interval(
                test["user_id"].to_numpy(), differences
            ),
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_unit": "user",
            "bootstrap_seed": RANDOM_SEED,
            "support_cohorts": support_metrics,
        },
    }


def read_inputs(features_path, feature_columns_path):
    config = json.loads(feature_columns_path.read_text(encoding="utf-8-sig"))
    feature_columns = config.get("model_features") if isinstance(config, dict) else config
    validate_feature_columns(feature_columns)
    columns = [*INPUT_COLUMNS, *feature_columns]
    if features_path.suffix.lower() in (".parquet", ".pq"):
        exposures = pd.read_parquet(features_path, columns=columns)
    else:
        dtypes = {column: "float32" for column in (*feature_columns, BASELINE_COLUMN)}
        dtypes.update({"split": "category", "user_id": "int64", "timestamp": "int64"})
        exposures = pd.read_csv(features_path, usecols=columns, dtype=dtypes)
    return exposures, feature_columns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True, help="Candidate features in CSV, CSV.GZ, or parquet")
    parser.add_argument("--feature-columns", type=Path, required=True, help="JSON list of approved model features")
    parser.add_argument("--output", type=Path, required=True, help="Destination metrics JSON")
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    parser.add_argument(
        "--user-history-ablation", action="store_true",
        help="Measure the contribution of user history in a matched validation experiment.",
    )
    args = parser.parse_args()

    exposures, feature_columns = read_inputs(args.features, args.feature_columns)

    with threadpool_limits(limits=args.threads):
        metrics = run(exposures, feature_columns, include_user_history_analysis=args.user_history_ablation)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Selected model: {metrics['selected_model']}")
    print(f"Test metrics: {metrics['test']['metrics']}")


if __name__ == "__main__":
    main()
