"""Train and evaluate the no-balance XGBoost baseline on temporal splits."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SPLITS_DIRECTORY = PROJECT_ROOT / "output/data/paysim/splits"
FULL_MODEL_DIRECTORY = PROJECT_ROOT / "output/legacy/baseline_models"
MODEL_DIRECTORY = PROJECT_ROOT / "output/legacy/no_balance_models"
TRAIN_FILE = SPLITS_DIRECTORY / "train.csv"
VALIDATION_FILE = SPLITS_DIRECTORY / "validation.csv"
TEST_FILE = SPLITS_DIRECTORY / "test.csv"
FULL_FEATURE_CONFIG_FILE = FULL_MODEL_DIRECTORY / "feature_configuration.json"
FULL_TEST_METRICS_FILE = FULL_MODEL_DIRECTORY / "xgboost_test_metrics.json"

TARGET = "isFraud"
NUMERICAL_FEATURES = ["step", "amount"]
RAW_FEATURES = ["type", *NUMERICAL_FEATURES]
CSV_COLUMNS = [*RAW_FEATURES, TARGET]
CSV_DTYPES = {
    "step": "uint16",
    "type": "category",
    "amount": "float32",
    "isFraud": "uint8",
}
FORBIDDEN_FEATURES = {
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "nameOrig",
    "nameDest",
    "isFlaggedFraud",
    TARGET,
}


def load_json(file_path: Path):
    with file_path.open(encoding="utf-8") as file:
        return json.load(file)


def load_and_encode_split(file_path: Path, type_categories: list[str] | None = None):
    """Load only no-balance features and one-hot encode type from train categories."""
    frame = pd.read_csv(file_path, usecols=CSV_COLUMNS, dtype=CSV_DTYPES)

    if type_categories is None:
        type_categories = sorted(frame["type"].dropna().astype(str).unique().tolist())

    frame["type"] = pd.Categorical(frame["type"], categories=type_categories)
    type_columns = [f"type_{category}" for category in type_categories]
    encoded_type = pd.get_dummies(frame["type"], prefix="type", dtype=np.uint8)
    encoded_type = encoded_type.reindex(columns=type_columns, fill_value=0)

    features = pd.concat([frame[NUMERICAL_FEATURES], encoded_type], axis=1)
    labels = frame[TARGET].to_numpy(dtype=np.uint8, copy=False)
    del frame, encoded_type
    return features, labels, type_categories


def find_best_f1_threshold(labels: np.ndarray, probabilities: np.ndarray):
    """Select the F1-optimal threshold from validation probabilities only."""
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    f1_values = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best_index = int(np.nanargmax(f1_values[:-1]))
    return float(thresholds[best_index]), float(f1_values[best_index])


def classification_metrics(labels, probabilities, predictions, matrix, prefix):
    """Calculate threshold-based and probability-based binary classification metrics."""
    return {
        "split": prefix,
        f"{prefix}_rows": int(len(labels)),
        f"{prefix}_fraud_rows": int(labels.sum()),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1_score": float(f1_score(labels, predictions, zero_division=0)),
        "pr_auc_average_precision": float(average_precision_score(labels, probabilities)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "accuracy_reference_only": float(accuracy_score(labels, predictions)),
        "false_positives": int(matrix[0, 1]),
        "false_negatives": int(matrix[1, 0]),
        "true_positives": int(matrix[1, 1]),
        "true_negatives": int(matrix[0, 0]),
    }


def save_confusion_matrix(matrix, file_path: Path):
    pd.DataFrame(
        matrix,
        index=["actual_normal", "actual_fraud"],
        columns=["predicted_normal", "predicted_fraud"],
    ).to_csv(file_path)


def main():
    required_files = [
        TRAIN_FILE,
        VALIDATION_FILE,
        TEST_FILE,
        FULL_FEATURE_CONFIG_FILE,
        FULL_TEST_METRICS_FILE,
    ]
    missing_files = [str(file_path) for file_path in required_files if not file_path.exists()]
    if missing_files:
        raise FileNotFoundError(f"Required files are missing: {missing_files}")

    MODEL_DIRECTORY.mkdir(exist_ok=True)
    full_feature_config = load_json(FULL_FEATURE_CONFIG_FILE)
    full_test_metrics = load_json(FULL_TEST_METRICS_FILE)
    full_xgboost_config = full_feature_config["xgboost_config_from_notebook"]
    max_bin = full_xgboost_config["max_bin"]
    nthread = full_xgboost_config["nthread"]

    print("Loading and encoding the train split with no balance features...")
    x_train, y_train, type_categories = load_and_encode_split(TRAIN_FILE)
    train_positives = int(y_train.sum())
    train_negatives = int(len(y_train) - train_positives)
    if train_positives == 0:
        raise ValueError("The train split contains no fraud transactions.")
    scale_pos_weight = train_negatives / train_positives

    print("Loading and encoding the validation split...")
    x_validation, y_validation, _ = load_and_encode_split(
        VALIDATION_FILE, type_categories
    )

    print("Building XGBoost matrices...")
    dtrain = xgb.QuantileDMatrix(
        x_train, label=y_train, max_bin=max_bin, nthread=nthread
    )
    dvalidation = xgb.QuantileDMatrix(
        x_validation,
        label=y_validation,
        max_bin=max_bin,
        ref=dtrain,
        nthread=nthread,
    )
    del x_train, y_train, x_validation
    gc.collect()

    parameters = {
        "objective": full_xgboost_config["objective"],
        "eval_metric": full_xgboost_config["eval_metric"],
        "tree_method": full_xgboost_config["tree_method"],
        "device": full_xgboost_config["device"],
        "max_bin": max_bin,
        "max_depth": full_xgboost_config["max_depth"],
        "min_child_weight": full_xgboost_config["min_child_weight"],
        "eta": full_xgboost_config["learning_rate"],
        "subsample": full_xgboost_config["subsample"],
        "colsample_bytree": full_xgboost_config["colsample_bytree"],
        "lambda": full_xgboost_config["reg_lambda"],
        "alpha": full_xgboost_config["reg_alpha"],
        "scale_pos_weight": scale_pos_weight,
        "seed": full_xgboost_config["seed"],
        "nthread": nthread,
    }

    print(f"Training no-balance baseline with scale_pos_weight={scale_pos_weight:.4f}...")
    evaluation_history = {}
    model = xgb.train(
        params=parameters,
        dtrain=dtrain,
        num_boost_round=full_feature_config["num_boost_round"],
        evals=[(dtrain, "train"), (dvalidation, "validation")],
        early_stopping_rounds=full_feature_config["early_stopping_rounds"],
        evals_result=evaluation_history,
        verbose_eval=50,
    )

    best_iteration = model.best_iteration + 1
    validation_probabilities = model.predict(
        dvalidation, iteration_range=(0, best_iteration)
    )
    frozen_validation_threshold, validation_best_f1 = find_best_f1_threshold(
        y_validation, validation_probabilities
    )
    validation_predictions = (
        validation_probabilities >= frozen_validation_threshold
    ).astype(np.uint8)
    validation_matrix = confusion_matrix(
        y_validation, validation_predictions, labels=[0, 1]
    )
    validation_metrics = classification_metrics(
        y_validation,
        validation_probabilities,
        validation_predictions,
        validation_matrix,
        "validation",
    )
    validation_metrics.update(
        {
            "best_iteration": int(best_iteration),
            "decision_threshold": frozen_validation_threshold,
            "validation_best_f1_during_threshold_selection": validation_best_f1,
            "scale_pos_weight_train_only": scale_pos_weight,
        }
    )

    # Test is loaded only after the model and its validation threshold are frozen.
    print("Loading the final temporal test split...")
    x_test, y_test, _ = load_and_encode_split(TEST_FILE, type_categories)
    expected_features = [*NUMERICAL_FEATURES, *(f"type_{value}" for value in type_categories)]
    leaked_columns = FORBIDDEN_FEATURES.intersection(x_test.columns)
    if leaked_columns or list(x_test.columns) != expected_features:
        raise ValueError("Feature leakage or unexpected test preprocessing detected.")

    dtest = xgb.DMatrix(x_test, feature_names=expected_features)
    test_probabilities = model.predict(dtest, iteration_range=(0, best_iteration))
    np.savez_compressed(MODEL_DIRECTORY / "test_probabilities.npz", probabilities=test_probabilities, labels=y_test)
    test_predictions = (test_probabilities >= frozen_validation_threshold).astype(np.uint8)
    test_matrix = confusion_matrix(y_test, test_predictions, labels=[0, 1])
    test_metrics = classification_metrics(
        y_test, test_probabilities, test_predictions, test_matrix, "test"
    )
    test_metrics.update(
        {
            "best_iteration_from_validation": int(best_iteration),
            "frozen_validation_threshold": frozen_validation_threshold,
            "threshold_was_optimized_on_test": False,
            "scale_pos_weight_train_only": scale_pos_weight,
        }
    )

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
                full_test_metrics["precision"],
                full_test_metrics["recall"],
                full_test_metrics["f1_score"],
                full_test_metrics["pr_auc_average_precision"],
                full_test_metrics["roc_auc"],
                full_test_metrics["false_positives"],
                full_test_metrics["false_negatives"],
            ],
            "No-Balance Baseline": [
                test_metrics["precision"],
                test_metrics["recall"],
                test_metrics["f1_score"],
                test_metrics["pr_auc_average_precision"],
                test_metrics["roc_auc"],
                test_metrics["false_positives"],
                test_metrics["false_negatives"],
            ],
        }
    )
    comparison["Difference (No-Balance - Full)"] = (
        comparison["No-Balance Baseline"] - comparison["Full Baseline"]
    )
    comparison_markdown = "| Metric | Full Baseline | No-Balance Baseline | Difference |\n|---|---:|---:|---:|\n" + "\n".join(
        f"| {metric} | {full_value:.6f} | {no_balance_value:.6f} | {difference:+.6f} |"
        for metric, full_value, no_balance_value, difference in comparison.itertuples(
            index=False, name=None
        )
    )

    model.save_model(MODEL_DIRECTORY / "xgboost_no_balance_model.json")
    (MODEL_DIRECTORY / "xgboost_no_balance_validation_metrics.json").write_text(
        json.dumps(validation_metrics, indent=2), encoding="utf-8"
    )
    (MODEL_DIRECTORY / "xgboost_no_balance_metrics.json").write_text(
        json.dumps(test_metrics, indent=2), encoding="utf-8"
    )
    save_confusion_matrix(
        validation_matrix, MODEL_DIRECTORY / "xgboost_no_balance_validation_confusion_matrix.csv"
    )
    save_confusion_matrix(
        test_matrix, MODEL_DIRECTORY / "xgboost_no_balance_confusion_matrix.csv"
    )
    comparison.to_csv(MODEL_DIRECTORY / "xgboost_full_vs_no_balance.csv", index=False)
    (MODEL_DIRECTORY / "xgboost_no_balance_training_history.json").write_text(
        json.dumps(evaluation_history, indent=2), encoding="utf-8"
    )
    (MODEL_DIRECTORY / "xgboost_no_balance_feature_configuration.json").write_text(
        json.dumps(
            {
                "raw_features": RAW_FEATURES,
                "numerical_features": NUMERICAL_FEATURES,
                "one_hot_type_categories_from_train": type_categories,
                "forbidden_features": sorted(FORBIDDEN_FEATURES),
                "target": TARGET,
                "xgboost_config_inherited_from_full_baseline": parameters,
                "scale_pos_weight_train_only": scale_pos_weight,
                "best_iteration_from_validation": int(best_iteration),
                "frozen_validation_threshold": frozen_validation_threshold,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    f1_change = test_metrics["f1_score"] - full_test_metrics["f1_score"]
    pr_auc_change = (
        test_metrics["pr_auc_average_precision"]
        - full_test_metrics["pr_auc_average_precision"]
    )
    report = f"""# XGBoost No-Balance Baseline Report

## Experiment setup

- Dataset: PAYSim
- Split method: Existing temporal train / validation / test splits
- Model: XGBoost
- Used features: `step`, `type` (one-hot encoded from train), `amount`
- Excluded features: `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`, `nameOrig`, `nameDest`, `isFlaggedFraud`
- Target: `isFraud` (label only)
- scale_pos_weight: {scale_pos_weight:.6f}, calculated only from train labels
- Best iteration: {best_iteration}, selected by validation early stopping
- Validation threshold: {frozen_validation_threshold:.6f}, selected by validation F1
- The frozen threshold was applied unchanged on test data.
- The test split was not used for hyperparameter tuning or threshold selection.

## Validation metrics

- Precision: {validation_metrics['precision']:.6f}
- Recall: {validation_metrics['recall']:.6f}
- F1: {validation_metrics['f1_score']:.6f}
- PR-AUC: {validation_metrics['pr_auc_average_precision']:.6f}
- ROC-AUC: {validation_metrics['roc_auc']:.6f}
- Accuracy (reference only): {validation_metrics['accuracy_reference_only']:.6f}
- False positives / false negatives: {validation_metrics['false_positives']} / {validation_metrics['false_negatives']}

## Final test comparison

{comparison_markdown}

## Test confusion matrix

| Actual / Predicted | Normal | Fraud |
|---|---:|---:|
| Normal | {test_metrics['true_negatives']:,} | {test_metrics['false_positives']:,} |
| Fraud | {test_metrics['false_negatives']:,} | {test_metrics['true_positives']:,} |

## Interpretation

Removing balance features changed test F1 by {f1_change:+.6f} and PR-AUC by {pr_auc_change:+.6f} versus the full baseline. The comparison uses the same temporal test split and unchanged full-baseline training settings; this experiment does not tune on test data.
"""
    (MODEL_DIRECTORY / "xgboost_no_balance_report.md").write_text(
        report, encoding="utf-8"
    )

    print("\nNo-balance baseline final comparison:")
    print(comparison.to_string(index=False))
    print("\nNo-balance test confusion matrix:")
    print(
        pd.DataFrame(
            test_matrix,
            index=["actual_normal", "actual_fraud"],
            columns=["predicted_normal", "predicted_fraud"],
        )
    )
    print(f"\nArtifacts saved to: {MODEL_DIRECTORY}")


if __name__ == "__main__":
    main()
