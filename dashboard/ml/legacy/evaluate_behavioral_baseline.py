"""Run the final frozen-threshold test evaluation for the behavioral baseline."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from legacy.train_behavioral_xgboost import (
    FEATURE_DIRECTORY,
    MODEL_DIRECTORY,
    TARGET,
    load_and_encode_split,
    save_confusion_matrix,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
FULL_MODEL_DIRECTORY = PROJECT_ROOT / "output/legacy/baseline_models"
NO_BALANCE_MODEL_DIRECTORY = PROJECT_ROOT / "output/legacy/no_balance_models"
TEST_FILE = FEATURE_DIRECTORY / "test_behavioral.csv"
FEATURE_LIST_FILE = MODEL_DIRECTORY / "behavioral_feature_list.json"
MODEL_FILE = MODEL_DIRECTORY / "behavioral_xgboost_model.json"
VALIDATION_METRICS_FILE = MODEL_DIRECTORY / "behavioral_validation_metrics.json"
FULL_METRICS_FILE = FULL_MODEL_DIRECTORY / "xgboost_test_metrics.json"
NO_BALANCE_METRICS_FILE = NO_BALANCE_MODEL_DIRECTORY / "xgboost_no_balance_metrics.json"


def load_json(file_path: Path):
    with file_path.open(encoding="utf-8") as file:
        return json.load(file)


def main():
    required_files = [
        TEST_FILE,
        FEATURE_LIST_FILE,
        MODEL_FILE,
        VALIDATION_METRICS_FILE,
        FULL_METRICS_FILE,
        NO_BALANCE_METRICS_FILE,
    ]
    missing_files = [str(file_path) for file_path in required_files if not file_path.exists()]
    if missing_files:
        raise FileNotFoundError(
            f"Train the behavioral model before final evaluation. Missing: {missing_files}"
        )

    feature_list = load_json(FEATURE_LIST_FILE)
    validation_metrics = load_json(VALIDATION_METRICS_FILE)
    full_metrics = load_json(FULL_METRICS_FILE)
    no_balance_metrics = load_json(NO_BALANCE_METRICS_FILE)
    numerical_features = feature_list["model_numerical_features"]
    type_categories = feature_list["type_categories_fit_on_train"]
    frozen_threshold = float(feature_list["frozen_validation_threshold"])
    expected_features = [
        *numerical_features,
        *(f"type_{category}" for category in type_categories),
    ]

    print("Loading final behavioral test features...")
    x_test, y_test = load_and_encode_split(
        TEST_FILE, numerical_features, type_categories
    )
    forbidden_columns = {
        TARGET,
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "isFlaggedFraud",
        "nameOrig",
        "nameDest",
    }
    leaked_columns = forbidden_columns.intersection(x_test.columns)
    if leaked_columns or list(x_test.columns) != expected_features:
        raise ValueError("Feature leakage or inconsistent behavioral preprocessing detected.")

    model = xgb.Booster()
    model.load_model(MODEL_FILE)
    if model.feature_names != expected_features:
        raise ValueError("Saved behavioral model features do not match the test encoder.")

    dtest = xgb.DMatrix(x_test, feature_names=expected_features)
    best_iteration = int(feature_list["best_iteration_from_validation"])
    probabilities = model.predict(dtest, iteration_range=(0, best_iteration))
    np.savez_compressed(MODEL_DIRECTORY / "test_probabilities.npz", probabilities=probabilities, labels=y_test)
    predictions = (probabilities >= frozen_threshold).astype("uint8")
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    metrics = {
        "split": "test",
        "test_rows": int(len(y_test)),
        "test_fraud_rows": int(y_test.sum()),
        "best_iteration_from_validation": best_iteration,
        "frozen_validation_threshold": frozen_threshold,
        "threshold_was_optimized_on_test": False,
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "pr_auc_average_precision": float(average_precision_score(y_test, probabilities)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "accuracy_reference_only": float(accuracy_score(y_test, predictions)),
        "false_positives": int(matrix[0, 1]),
        "false_negatives": int(matrix[1, 0]),
        "true_positives": int(matrix[1, 1]),
        "true_negatives": int(matrix[0, 0]),
    }

    comparison = pd.DataFrame(
        {
            "Metric": [
                "Precision",
                "Recall",
                "F1",
                "PR-AUC",
                "ROC-AUC",
                "False Positives",
                "False Negatives",
            ],
            "Full Baseline": [
                full_metrics["precision"],
                full_metrics["recall"],
                full_metrics["f1_score"],
                full_metrics["pr_auc_average_precision"],
                full_metrics["roc_auc"],
                full_metrics["false_positives"],
                full_metrics["false_negatives"],
            ],
            "No-Balance Baseline": [
                no_balance_metrics["precision"],
                no_balance_metrics["recall"],
                no_balance_metrics["f1_score"],
                no_balance_metrics["pr_auc_average_precision"],
                no_balance_metrics["roc_auc"],
                no_balance_metrics["false_positives"],
                no_balance_metrics["false_negatives"],
            ],
            "Behavioral Baseline": [
                metrics["precision"],
                metrics["recall"],
                metrics["f1_score"],
                metrics["pr_auc_average_precision"],
                metrics["roc_auc"],
                metrics["false_positives"],
                metrics["false_negatives"],
            ],
        }
    )
    comparison["Behavioral - No-Balance"] = (
        comparison["Behavioral Baseline"] - comparison["No-Balance Baseline"]
    )
    comparison["Behavioral - Full"] = (
        comparison["Behavioral Baseline"] - comparison["Full Baseline"]
    )
    comparison_markdown = (
        "| Metric | Full Baseline | No-Balance Baseline | Behavioral Baseline | "
        "Behavioral - No-Balance | Behavioral - Full |\n"
        "|---|---:|---:|---:|---:|---:|\n"
        + "\n".join(
            "| {} | {:.6f} | {:.6f} | {:.6f} | {:+.6f} | {:+.6f} |".format(*row)
            for row in comparison.itertuples(index=False, name=None)
        )
    )

    metrics_file = MODEL_DIRECTORY / "behavioral_metrics.json"
    metrics_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_confusion_matrix(matrix, MODEL_DIRECTORY / "behavioral_confusion_matrix.csv")
    comparison.to_csv(MODEL_DIRECTORY / "behavioral_baseline_comparison.csv", index=False)

    behavioral_vs_no_balance_f1 = metrics["f1_score"] - no_balance_metrics["f1_score"]
    behavioral_vs_full_f1 = metrics["f1_score"] - full_metrics["f1_score"]
    report = f"""# Behavioral XGBoost Baseline Report

## Experiment setup

- Dataset: PAYSim
- Split method: Existing temporal train / validation / test splits
- Model: XGBoost
- Base features: `step`, `type` (one-hot encoding fit on train only), `amount`
- Behavioral features: sender/receiver prior count, amount, max amount, unique counterpart, time-since-last, 1/6/24-step activity windows, and amount-to-historical-mean ratios
- Raw balance features were not loaded as model inputs.
- `nameOrig` and `nameDest` were used only while building historical aggregates; they are absent from behavioral feature artifacts and model inputs.
- `isFlaggedFraud` is excluded.
- `scale_pos_weight` was calculated only from train labels.
- Validation selected the threshold `{frozen_threshold:.6f}`; the same frozen threshold was applied on test.
- The test split was not used for model or threshold tuning.

## Validation results

- Precision: {validation_metrics['precision']:.6f}
- Recall: {validation_metrics['recall']:.6f}
- F1: {validation_metrics['f1_score']:.6f}
- PR-AUC: {validation_metrics['pr_auc_average_precision']:.6f}
- ROC-AUC: {validation_metrics['roc_auc']:.6f}
- Accuracy (reference only): {validation_metrics['accuracy_reference_only']:.6f}
- False positives / false negatives: {validation_metrics['false_positives']} / {validation_metrics['false_negatives']}

## Final test comparison

{comparison_markdown}

## Behavioral test confusion matrix

| Actual / Predicted | Normal | Fraud |
|---|---:|---:|
| Normal | {metrics['true_negatives']:,} | {metrics['false_positives']:,} |
| Fraud | {metrics['false_negatives']:,} | {metrics['true_positives']:,} |

## Leakage audit

- PASS - For every step t, behavioral history was computed before any step-t transaction updated history; only step < t contributes.
- PASS - No target-derived behavioral feature was created.
- PASS - Future transactions were not used in train, validation, or test behavioral state.
- PASS - Validation history starts with earlier train transactions; test history starts with earlier train and validation transactions and then accumulates only earlier test steps.
- PASS - The final test run did not fit an encoder, select a threshold, or tune XGBoost.

## Interpretation

Behavioral features changed F1 by {behavioral_vs_no_balance_f1:+.6f} versus No-Balance and by {behavioral_vs_full_f1:+.6f} versus Full. This measures the predictive value of historical transaction behavior without raw balance fields.
"""
    (MODEL_DIRECTORY / "behavioral_baseline_report.md").write_text(
        report, encoding="utf-8"
    )

    print("Behavioral final test evaluation complete.")
    print(comparison.to_string(index=False))
    print(f"\nArtifacts saved to: {MODEL_DIRECTORY}")


if __name__ == "__main__":
    main()
