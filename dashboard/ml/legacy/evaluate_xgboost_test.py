"""Evaluate the frozen XGBoost baseline once on the temporal test split."""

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

from legacy.train_xgboost_baseline import (
    NUMERICAL_FEATURES,
    RAW_FEATURES,
    TARGET,
    load_and_encode_split,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SPLITS_DIRECTORY = PROJECT_ROOT / "output/data/paysim/splits"
MODEL_DIRECTORY = PROJECT_ROOT / "output/legacy/baseline_models"
TEST_FILE = SPLITS_DIRECTORY / "test.csv"
SPLIT_SUMMARY_FILE = SPLITS_DIRECTORY / "split_summary.csv"
MODEL_FILE = MODEL_DIRECTORY / "xgboost_baseline.json"
FEATURE_CONFIG_FILE = MODEL_DIRECTORY / "feature_configuration.json"
VALIDATION_METRICS_FILE = MODEL_DIRECTORY / "validation_metrics.json"
VALIDATION_MATRIX_FILE = MODEL_DIRECTORY / "validation_confusion_matrix.csv"

# This is the rounded validation threshold supplied for the final evaluation.
# It is intentionally not recalculated from test probabilities.
FROZEN_VALIDATION_THRESHOLD = 0.953249
FORBIDDEN_FEATURES = {TARGET, "isFlaggedFraud", "nameOrig", "nameDest"}


def load_json(file_path: Path):
    with file_path.open(encoding="utf-8") as file:
        return json.load(file)


def validate_artifacts(feature_config: dict, validation_metrics: dict):
    """Fail early if the saved artifacts do not match the expected baseline."""
    if feature_config["raw_features"] != RAW_FEATURES:
        raise ValueError("Saved raw features do not match the baseline feature definition.")
    if feature_config["numerical_features"] != NUMERICAL_FEATURES:
        raise ValueError("Saved numerical features do not match the baseline definition.")
    if TARGET in feature_config["raw_features"]:
        raise ValueError("Target leakage detected in saved raw features.")
    if set(feature_config["excluded_columns"]) != {"nameOrig", "nameDest", "isFlaggedFraud"}:
        raise ValueError("Saved excluded-column configuration is unexpected.")
    if "decision_threshold" not in validation_metrics:
        raise ValueError("The saved validation threshold is missing.")
    if round(float(validation_metrics["decision_threshold"]), 6) != round(FROZEN_VALIDATION_THRESHOLD, 6):
        raise ValueError("The frozen threshold does not match the saved validation threshold.")
    if abs(
        feature_config["scale_pos_weight_train_only"]
        - feature_config["train_ratio_scale_pos_weight"]
    ) > 1e-12:
        raise ValueError("Saved scale_pos_weight does not match the train-only ratio.")


def load_validation_confusion_matrix():
    matrix = pd.read_csv(VALIDATION_MATRIX_FILE, index_col=0)
    return {
        "false_positives": int(matrix.loc["actual_normal", "predicted_fraud"]),
        "false_negatives": int(matrix.loc["actual_fraud", "predicted_normal"]),
    }


def evaluate_test_set():
    required_files = [
        TEST_FILE,
        MODEL_FILE,
        FEATURE_CONFIG_FILE,
        VALIDATION_METRICS_FILE,
        VALIDATION_MATRIX_FILE,
        SPLIT_SUMMARY_FILE,
    ]
    missing_files = [str(file_path) for file_path in required_files if not file_path.exists()]
    if missing_files:
        raise FileNotFoundError(f"Required baseline artifacts are missing: {missing_files}")

    feature_config = load_json(FEATURE_CONFIG_FILE)
    validation_metrics = load_json(VALIDATION_METRICS_FILE)
    validate_artifacts(feature_config, validation_metrics)

    type_categories = feature_config["one_hot_type_categories_from_train"]
    print("Loading the test split with the train-fitted type encoder...")
    x_test, y_test, _ = load_and_encode_split(TEST_FILE, type_categories)

    # Leakage guard: these columns must not be present in the model matrix.
    leaked_columns = FORBIDDEN_FEATURES.intersection(x_test.columns)
    if leaked_columns:
        raise ValueError(f"Feature leakage detected: {sorted(leaked_columns)}")

    expected_features = [*NUMERICAL_FEATURES, *(f"type_{value}" for value in type_categories)]
    if list(x_test.columns) != expected_features:
        raise ValueError("Test preprocessing produced unexpected feature columns.")

    test_min_step = int(x_test["step"].min())
    test_max_step = int(x_test["step"].max())
    split_summary = pd.read_csv(SPLIT_SUMMARY_FILE).set_index("split")
    if (
        test_min_step != int(split_summary.loc["test", "first_step"])
        or test_max_step != int(split_summary.loc["test", "last_step"])
        or int(split_summary.loc["validation", "last_step"])
        >= int(split_summary.loc["test", "first_step"])
    ):
        raise ValueError("Temporal split boundary check failed.")

    model = xgb.Booster()
    model.load_model(MODEL_FILE)
    if model.feature_names != expected_features:
        raise ValueError("Saved model feature names do not match test preprocessing.")

    dtest = xgb.DMatrix(x_test, feature_names=expected_features)
    best_iteration = int(validation_metrics["best_iteration"])
    test_probabilities = model.predict(dtest, iteration_range=(0, best_iteration))
    np.savez_compressed(MODEL_DIRECTORY / "test_probabilities.npz", probabilities=test_probabilities, labels=y_test)
    test_predictions = (test_probabilities >= FROZEN_VALIDATION_THRESHOLD).astype("uint8")

    matrix = confusion_matrix(y_test, test_predictions, labels=[0, 1])
    metrics = {
        "split": "test",
        "best_iteration_from_validation": best_iteration,
        "frozen_validation_threshold": FROZEN_VALIDATION_THRESHOLD,
        "saved_validation_threshold": float(validation_metrics["decision_threshold"]),
        "threshold_was_optimized_on_test": False,
        "test_rows": int(len(y_test)),
        "test_fraud_rows": int(y_test.sum()),
        "precision": float(precision_score(y_test, test_predictions, zero_division=0)),
        "recall": float(recall_score(y_test, test_predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, test_predictions, zero_division=0)),
        "pr_auc_average_precision": float(average_precision_score(y_test, test_probabilities)),
        "roc_auc": float(roc_auc_score(y_test, test_probabilities)),
        "accuracy_reference_only": float(accuracy_score(y_test, test_predictions)),
        "false_positives": int(matrix[0, 1]),
        "false_negatives": int(matrix[1, 0]),
        "true_positives": int(matrix[1, 1]),
        "true_negatives": int(matrix[0, 0]),
        "test_first_step": test_min_step,
        "test_last_step": test_max_step,
    }

    validation_errors = load_validation_confusion_matrix()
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
            "Validation": [
                validation_metrics["precision"],
                validation_metrics["recall"],
                validation_metrics["f1_score"],
                validation_metrics["pr_auc_average_precision"],
                validation_metrics["roc_auc"],
                validation_errors["false_positives"],
                validation_errors["false_negatives"],
            ],
            "Test": [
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
    comparison.to_csv(MODEL_DIRECTORY / "xgboost_validation_vs_test.csv", index=False)
    comparison_markdown = "| Metric | Validation | Test |\n|---|---:|---:|\n" + "\n".join(
        f"| {row.Metric} | {row.Validation:.6f} | {row.Test:.6f} |"
        for row in comparison.itertuples(index=False)
    )

    score_deltas = {
        "Precision": metrics["precision"] - validation_metrics["precision"],
        "Recall": metrics["recall"] - validation_metrics["recall"],
        "F1": metrics["f1_score"] - validation_metrics["f1_score"],
        "PR-AUC": metrics["pr_auc_average_precision"]
        - validation_metrics["pr_auc_average_precision"],
        "ROC-AUC": metrics["roc_auc"] - validation_metrics["roc_auc"],
    }
    significant_score_deltas = {
        metric: delta for metric, delta in score_deltas.items() if abs(delta) >= 0.05
    }
    performance_comment = (
        "No score difference of 0.05 or more was observed between validation and test."
        if not significant_score_deltas
        else "Material validation-to-test score differences (absolute difference >= 0.05): "
        + ", ".join(f"{metric}={delta:+.4f}" for metric, delta in significant_score_deltas.items())
        + ". The model was not retuned."
    )

    leakage_audit = [
        "PASS — Test features contain only the saved baseline feature set.",
        "PASS — isFraud is used only as the test label, not as a model feature.",
        "PASS — isFlaggedFraud, nameOrig, and nameDest are excluded.",
        "PASS — Type encoding uses categories saved from the train-fitted encoder.",
        "PASS — The test time-step range starts after the validation time-step range.",
        "PASS — scale_pos_weight in the saved configuration equals the train-only ratio.",
        "PASS — Test probabilities are evaluated with the frozen validation threshold; no test threshold search was performed.",
    ]

    (MODEL_DIRECTORY / "xgboost_test_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    pd.DataFrame(
        matrix,
        index=["actual_normal", "actual_fraud"],
        columns=["predicted_normal", "predicted_fraud"],
    ).to_csv(MODEL_DIRECTORY / "xgboost_test_confusion_matrix.csv")

    report = f"""# XGBoost Baseline Final Test Report

## Experiment setup

- Dataset: PAYSim
- Split method: Temporal (`step`), with test steps {test_min_step}–{test_max_step}
- Model: XGBoost
- Validation threshold: {FROZEN_VALIDATION_THRESHOLD:.6f}
- The threshold was not changed on test data.
- The test split was not used for model tuning or hyperparameter selection.
- Best iteration was inherited from validation: {best_iteration}

### Features

- Used: {', '.join(RAW_FEATURES)} (`type` one-hot encoded using train categories)
- Excluded: `nameOrig`, `nameDest`, `isFlaggedFraud`
- Target: `isFraud` (label only)

## Validation and test comparison

{comparison_markdown}

## Test split results

- Total transactions: {metrics['test_rows']:,}
- Fraud transactions: {metrics['test_fraud_rows']:,}
- Accuracy (reference only): {metrics['accuracy_reference_only']:.6f}
- Precision: {metrics['precision']:.6f}
- Recall: {metrics['recall']:.6f}
- F1-score: {metrics['f1_score']:.6f}
- PR-AUC / Average Precision: {metrics['pr_auc_average_precision']:.6f}
- ROC-AUC: {metrics['roc_auc']:.6f}

## Test confusion matrix

| Actual / Predicted | Normal | Fraud |
|---|---:|---:|
| Normal | {metrics['true_negatives']:,} | {metrics['false_positives']:,} |
| Fraud | {metrics['false_negatives']:,} | {metrics['true_positives']:,} |

## Leakage and methodology audit

{chr(10).join(f'- {item}' for item in leakage_audit)}

## Interpretation

{performance_comment}
This final test run does not change the model, hyperparameters, or decision threshold.
"""
    (MODEL_DIRECTORY / "xgboost_baseline_report.md").write_text(
        report, encoding="utf-8"
    )

    print("Final temporal test evaluation complete.")
    print(comparison.to_string(index=False))
    print("\nTest confusion matrix:")
    print(pd.DataFrame(matrix, index=["actual_normal", "actual_fraud"], columns=["predicted_normal", "predicted_fraud"]))
    print(f"\nArtifacts saved to: {MODEL_DIRECTORY}")


if __name__ == "__main__":
    evaluate_test_set()
