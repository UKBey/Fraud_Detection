"""Train and validate an XGBoost baseline without loading the test split."""

from __future__ import annotations

import gc
import json
import os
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
TRAIN_FILE = SPLITS_DIRECTORY / "train.csv"
VALIDATION_FILE = SPLITS_DIRECTORY / "validation.csv"
MODEL_DIRECTORY = PROJECT_ROOT / "output/legacy/baseline_models"

TARGET = "isFraud"
NUMERICAL_FEATURES = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]
RAW_FEATURES = ["type", *NUMERICAL_FEATURES]
CSV_COLUMNS = [*RAW_FEATURES, TARGET]
CSV_DTYPES = {
    "step": "uint16",
    "type": "category",
    "amount": "float32",
    "oldbalanceOrg": "float32",
    "newbalanceOrig": "float32",
    "oldbalanceDest": "float32",
    "newbalanceDest": "float32",
    "isFraud": "uint8",
}
DEFAULT_XGBOOST_CONFIG = {
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "device": "cpu",
    "tree_method": "hist",
    "max_bin": 256,
    "max_depth": 8,
    "min_child_weight": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "reg_alpha": 0.0,
    "scale_pos_weight": None,
    "seed": 42,
    "nthread": os.cpu_count() or 1,
}
DEFAULT_NUM_BOOST_ROUND = 1_500
DEFAULT_EARLY_STOPPING_ROUNDS = 100


def get_xgboost_config():
    """Read optional notebook settings without changing the script."""
    notebook_config = globals().get("XGBOOST_CONFIG", {})
    if not isinstance(notebook_config, dict):
        raise TypeError("XGBOOST_CONFIG must be a dictionary.")
    unknown_settings = set(notebook_config) - set(DEFAULT_XGBOOST_CONFIG)
    if unknown_settings:
        raise ValueError(f"Unknown XGBOOST_CONFIG settings: {sorted(unknown_settings)}")
    return {**DEFAULT_XGBOOST_CONFIG, **notebook_config}


def get_round_settings():
    """Read optional notebook round settings without changing the script."""
    num_boost_round = globals().get("NUM_BOOST_ROUND", DEFAULT_NUM_BOOST_ROUND)
    early_stopping_rounds = globals().get(
        "EARLY_STOPPING_ROUNDS", DEFAULT_EARLY_STOPPING_ROUNDS
    )
    if not isinstance(num_boost_round, int) or num_boost_round < 1:
        raise ValueError("NUM_BOOST_ROUND must be a positive integer.")
    if not isinstance(early_stopping_rounds, int) or early_stopping_rounds < 1:
        raise ValueError("EARLY_STOPPING_ROUNDS must be a positive integer.")
    return num_boost_round, early_stopping_rounds


def load_and_encode_split(file_path: Path, type_categories: list[str] | None = None):
    """Load only approved columns and one-hot encode type with train categories."""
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
    """Use validation predictions only to choose the decision threshold."""
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    f1_values = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best_index = int(np.nanargmax(f1_values[:-1]))
    return float(thresholds[best_index]), float(f1_values[best_index])


def main():
    if not TRAIN_FILE.exists() or not VALIDATION_FILE.exists():
        raise FileNotFoundError(
            "Create the time-based splits first by running split_dataset_by_time.py."
        )

    MODEL_DIRECTORY.mkdir(exist_ok=True)
    config = get_xgboost_config()
    num_boost_round, early_stopping_rounds = get_round_settings()
    if config["tree_method"] != "hist":
        raise ValueError("This memory-efficient baseline requires tree_method='hist'.")

    # Train data defines both the category encoding and imbalance weight.
    print("Loading and encoding the train split...")
    x_train, y_train, type_categories = load_and_encode_split(TRAIN_FILE)
    train_positives = int(y_train.sum())
    train_negatives = int(len(y_train) - train_positives)
    if train_positives == 0:
        raise ValueError("The train split contains no fraud transactions.")
    train_ratio_scale_pos_weight = train_negatives / train_positives
    scale_pos_weight = config["scale_pos_weight"]
    if scale_pos_weight is None:
        scale_pos_weight = train_ratio_scale_pos_weight
    config["scale_pos_weight"] = float(scale_pos_weight)

    print("Loading and encoding the validation split...")
    x_validation, y_validation, _ = load_and_encode_split(
        VALIDATION_FILE, type_categories
    )

    # QuantileDMatrix and hist reduce intermediate memory use for this large dataset.
    print("Building memory-efficient XGBoost matrices...")
    dtrain = xgb.QuantileDMatrix(
        x_train,
        label=y_train,
        max_bin=config["max_bin"],
        nthread=config["nthread"],
    )
    dvalidation = xgb.QuantileDMatrix(
        x_validation,
        label=y_validation,
        max_bin=config["max_bin"],
        ref=dtrain,
        nthread=config["nthread"],
    )
    del x_train, y_train, x_validation
    gc.collect()

    parameters = {
        "objective": config["objective"],
        "eval_metric": config["eval_metric"],
        "tree_method": config["tree_method"],
        "device": config["device"],
        "max_bin": config["max_bin"],
        "max_depth": config["max_depth"],
        "min_child_weight": config["min_child_weight"],
        "eta": config["learning_rate"],
        "subsample": config["subsample"],
        "colsample_bytree": config["colsample_bytree"],
        "lambda": config["reg_lambda"],
        "alpha": config["reg_alpha"],
        "scale_pos_weight": config["scale_pos_weight"],
        "seed": config["seed"],
        "nthread": config["nthread"],
    }

    evaluation_history = {}
    print(f"Training with scale_pos_weight={config['scale_pos_weight']:.4f}...")
    model = xgb.train(
        params=parameters,
        dtrain=dtrain,
        num_boost_round=num_boost_round,
        evals=[(dtrain, "train"), (dvalidation, "validation")],
        early_stopping_rounds=early_stopping_rounds,
        evals_result=evaluation_history,
        verbose_eval=50,
    )

    best_iteration = model.best_iteration + 1
    validation_probabilities = model.predict(
        dvalidation, iteration_range=(0, best_iteration))
    threshold, validation_best_f1 = find_best_f1_threshold(
        y_validation, validation_probabilities
    )
    validation_predictions = (validation_probabilities >= threshold).astype(np.uint8)

    matrix = confusion_matrix(y_validation, validation_predictions, labels=[0, 1])
    metrics = {
        "split": "validation",
        "best_iteration": int(best_iteration),
        "decision_threshold": threshold,
        "scale_pos_weight_train_only": float(config["scale_pos_weight"]),
        "precision": float(precision_score(y_validation, validation_predictions, zero_division=0)),
        "recall": float(recall_score(y_validation, validation_predictions, zero_division=0)),
        "f1_score": float(f1_score(y_validation, validation_predictions, zero_division=0)),
        "pr_auc_average_precision": float(average_precision_score(y_validation, validation_probabilities)),
        "roc_auc": float(roc_auc_score(y_validation, validation_probabilities)),
        "accuracy_reference_only": float(accuracy_score(y_validation, validation_predictions)),
        "validation_best_f1_during_threshold_selection": validation_best_f1,
        "train_rows": int(dtrain.num_row()),
        "validation_rows": int(dvalidation.num_row()),
        "train_fraud_rows": train_positives,
        "validation_fraud_rows": int(y_validation.sum()),
    }

    model.save_model(MODEL_DIRECTORY / "xgboost_baseline.json")
    (MODEL_DIRECTORY / "feature_configuration.json").write_text(
        json.dumps(
            {
                "raw_features": RAW_FEATURES,
                "numerical_features": NUMERICAL_FEATURES,
                "one_hot_type_categories_from_train": type_categories,
                "excluded_columns": ["nameOrig", "nameDest", "isFlaggedFraud"],
                "target": TARGET,
                "xgboost_config_from_notebook": config,
                "scale_pos_weight_train_only": config["scale_pos_weight"],
                "train_ratio_scale_pos_weight": train_ratio_scale_pos_weight,
                "num_boost_round": num_boost_round,
                "early_stopping_rounds": early_stopping_rounds,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (MODEL_DIRECTORY / "validation_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    pd.DataFrame(
        matrix,
        index=["actual_normal", "actual_fraud"],
        columns=["predicted_normal", "predicted_fraud"],
    ).to_csv(MODEL_DIRECTORY / "validation_confusion_matrix.csv")
    (MODEL_DIRECTORY / "training_history.json").write_text(
        json.dumps(evaluation_history, indent=2), encoding="utf-8"
    )

    print("\nValidation metrics (the test split was not loaded):")
    for metric_name, metric_value in metrics.items():
        if isinstance(metric_value, float):
            print(f"{metric_name:45}: {metric_value:.6f}")
        else:
            print(f"{metric_name:45}: {metric_value}")
    print("\nConfusion matrix:")
    print(pd.DataFrame(matrix, index=["actual_normal", "actual_fraud"], columns=["predicted_normal", "predicted_fraud"]))
    print(f"\nModel and validation artifacts saved to: {MODEL_DIRECTORY}")


if __name__ == "__main__":
    main()
