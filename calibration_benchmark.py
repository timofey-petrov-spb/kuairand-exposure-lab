"""Audit the calibration of the frozen chronological HGB model."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from rank import (
    BASELINE,
    BASELINE_COLUMN,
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


BIN_COUNT = 10
CALIBRATED = "hist_gradient_boosting_logit_offset"


def fit_offset(probabilities, outcomes):
    """Solve the one-parameter log loss optimum on the validation rows."""
    log_odds = logit(probabilities)
    observed_rate = float(outcomes.mean())
    target = logit(observed_rate)
    return float(brentq(
        lambda offset: expit(log_odds + offset).mean() - observed_rate,
        target - log_odds.max() - 1,
        target - log_odds.min() + 1,
    ))


def reliability(outcomes, probabilities):
    indexes = np.minimum((probabilities * BIN_COUNT).astype(int), BIN_COUNT - 1)
    counts = np.bincount(indexes, minlength=BIN_COUNT)
    forecast_sums = np.bincount(indexes, weights=probabilities, minlength=BIN_COUNT)
    observed_sums = np.bincount(indexes, weights=outcomes, minlength=BIN_COUNT)
    return {
        "mean_forecast": float(probabilities.mean()),
        "observed_response_rate": float(outcomes.mean()),
        "ece": float(np.abs(forecast_sums - observed_sums).sum() / len(outcomes)),
        "bins": [
            {
                "lower": index / BIN_COUNT,
                "upper": (index + 1) / BIN_COUNT,
                "rows": int(count),
                "mean_forecast": float(forecast_sums[index] / count) if count else None,
                "observed_response_rate": float(observed_sums[index] / count) if count else None,
            }
            for index, count in enumerate(counts)
        ],
    }


def evaluate(split, raw, offset):
    outcomes = split["clicked"].to_numpy(dtype=np.int8)
    probabilities = {
        BASELINE: split[BASELINE_COLUMN].to_numpy(dtype=np.float64),
        BOOSTING: raw,
        CALIBRATED: expit(logit(raw) + offset),
    }
    losses = {name: log_losses(outcomes, predictions) for name, predictions in probabilities.items()}
    summary = {
        name: {
            **metric_summary(outcomes, predictions, losses[name]),
            **reliability(outcomes, predictions),
        }
        for name, predictions in probabilities.items()
    }
    return {"coverage": coverage(split), "models": summary}, losses[CALIBRATED] - losses[BOOSTING]


def run(exposures, features):
    splits = split_exposures(exposures, features)
    train = splits["train"]
    validation = splits["validation"]
    test = splits["test"]
    model = make_hist_gradient_boosting().fit(train[features], train["clicked"])
    validation_raw = model.predict_proba(validation[features])[:, 1]
    test_raw = model.predict_proba(test[features])[:, 1]
    if not all(((raw > 0) & (raw < 1)).all() for raw in (validation_raw, test_raw)):
        raise ValueError("Logit calibration requires HGB probabilities strictly between zero and one.")
    offset = fit_offset(validation_raw, validation["clicked"].to_numpy())
    validation_report, _ = evaluate(validation, validation_raw, offset)
    retrospective, losses_delta = evaluate(test, test_raw, offset)
    interval = user_bootstrap_interval(test["user_id"].to_numpy(), losses_delta)
    return {
        "protocol": {
            "target": "Recorded response to a video exposure (is_click)",
            "hgb_fit": "Original training split and fixed HGB parameters",
            "calibration_fit": "Fit a single logit intercept on the original validation split; validation diagnostics are in-sample for the offset.",
            "evaluation": "Retrospective audit on the previously evaluated test period; no fresh holdout.",
            "ece": "Exposure-weighted absolute forecast versus response gap, using ten fixed equal-width probability bins. Intervals include the lower edge; the final interval also includes 1.",
            "test_uncertainty": "Paired user-level bootstrap for fixed forecasts; it does not refit HGB or the offset.",
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": RANDOM_SEED,
        },
        "logit_offset": offset,
        "validation_at_calibration_fit": validation_report,
        "retrospective_test": {
            **retrospective,
            "delta_log_loss_calibrated_minus_original": float(losses_delta.mean()),
            "delta_log_loss_95pct_user_bootstrap_interval": interval,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--feature-columns", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()

    exposures, features = read_inputs(args.features, args.feature_columns)
    with threadpool_limits(limits=args.threads):
        report = run(exposures, features)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    test = report["retrospective_test"]
    print("Retrospective test log loss delta:", test["delta_log_loss_calibrated_minus_original"])


if __name__ == "__main__":
    main()
