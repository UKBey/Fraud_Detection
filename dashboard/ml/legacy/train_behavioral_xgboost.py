"""Train the behavioral XGBoost baseline using train and validation only."""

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
FEATURE_DIRECTORY = PROJECT_ROOT / "output/data/paysim/behavioral"
FULL_MODEL_DIRECTORY = PROJECT_ROOT / "output/legacy/baseline_models"
MODEL_DIRECTORY = PROJECT_ROOT / "output/legacy/behavioral_models"
METADATA_FILE = FEATURE_DIRECTORY / "behavioral_feature_metadata.json"
FULL_FEATURE_CONFIG_FILE = FULL_MODEL_DIRECTORY / "feature_configuration.json"
TARGET = "isFraud"


def load_json(file_path: Path):
    with file_path.open(encoding="utf-8") as file:
        return json.load(file)


def load_and_encode_split(file_path: Path, numerical_features, type_categories):
    """Load approved behavioral features and apply the train-fitted type encoding."""
    columns = [*numerical_features, "type", TARGET]
    dtypes = {feature: "float32" for feature in numerical_features}
    dtypes.update({"step": "uint16", "type": "category", TARGET: "uint8"})
    frame = pd.read_csv(file_path, usecols=columns, dtype=dtypes)

    frame["type"] = pd.Categorical(frame["type"], categories=type_categories)
    type_columns = [f"type_{category}" for category in type_categories]
    encoded_type = pd.get_dummies(frame["type"], prefix="type", dtype=np.uint8)
    encoded_type = encoded_type.reindex(columns=type_columns, fill_value=0)

    features = pd.concat([frame[numerical_features], encoded_type], axis=1)
    labels = frame[TARGET].to_numpy(dtype=np.uint8, copy=False)
    del frame, encoded_type
    return features, labels


def find_best_f1_threshold(labels: np.ndarray, probabilities: np.ndarray):
    """Choose the decision threshold from validation predictions only."""
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    f1_values = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best_index = int(np.nanargmax(f1_values[:-1]))
    return float(thresholds[best_index]), float(f1_values[best_index])


def classification_metrics(labels, probabilities, predictions, matrix, split_name):
    return {
        "split": split_name,
        f"{split_name}_rows": int(len(labels)),
        f"{split_name}_fraud_rows": int(labels.sum()),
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
        METADATA_FILE,
        FULL_FEATURE_CONFIG_FILE,
        FEATURE_DIRECTORY / "train_behavioral.csv",
        FEATURE_DIRECTORY / "validation_behavioral.csv",
    ]
    missing_files = [str(file_path) for file_path in required_files if not file_path.exists()]
    if missing_files:
        raise FileNotFoundError(
            f"Build behavioral features before training. Missing: {missing_files}"
        )

    metadata = load_json(METADATA_FILE)
    full_feature_config = load_json(FULL_FEATURE_CONFIG_FILE)
    numerical_features = metadata["model_numerical_features"]
    type_categories = metadata["type_categories_fit_on_train"]
    full_xgboost_config = full_feature_config["xgboost_config_from_notebook"]
    train_file = FEATURE_DIRECTORY / "train_behavioral.csv"
    validation_file = FEATURE_DIRECTORY / "validation_behavioral.csv"
    MODEL_DIRECTORY.mkdir(exist_ok=True)

    print("Loading behavioral train features...")
    x_train, y_train = load_and_encode_split(
        train_file, numerical_features, type_categories
    )
    train_positives = int(y_train.sum())
    train_negatives = int(len(y_train) - train_positives)
    if train_positives == 0:
        raise ValueError("The behavioral train split contains no fraud rows.")
    scale_pos_weight = train_negatives / train_positives

    print("Loading behavioral validation features...")
    x_validation, y_validation = load_and_encode_split(
        validation_file, numerical_features, type_categories
    )
    max_bin = full_xgboost_config["max_bin"]
    nthread = full_xgboost_config["nthread"]

    print("Building memory-efficient XGBoost matrices...")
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
    evaluation_history = {}
    print(f"Training behavioral baseline with scale_pos_weight={scale_pos_weight:.4f}...")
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
    frozen_threshold, validation_best_f1 = find_best_f1_threshold(
        y_validation, validation_probabilities
    )
    validation_predictions = (validation_probabilities >= frozen_threshold).astype(
        np.uint8
    )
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
            "decision_threshold": frozen_threshold,
            "validation_best_f1_during_threshold_selection": validation_best_f1,
            "scale_pos_weight_train_only": scale_pos_weight,
        }
    )

    expected_features = [
        *numerical_features,
        *(f"type_{category}" for category in type_categories),
    ]
    gain_scores = model.get_score(importance_type="gain")
    feature_importance = pd.DataFrame(
        {
            "feature": expected_features,
            "gain": [float(gain_scores.get(feature, 0.0)) for feature in expected_features],
        }
    ).sort_values("gain", ascending=False)

    model.save_model(MODEL_DIRECTORY / "behavioral_xgboost_model.json")
    (MODEL_DIRECTORY / "behavioral_validation_metrics.json").write_text(
        json.dumps(validation_metrics, indent=2), encoding="utf-8"
    )
    save_confusion_matrix(
        validation_matrix, MODEL_DIRECTORY / "behavioral_validation_confusion_matrix.csv"
    )
    feature_importance.to_csv(
        MODEL_DIRECTORY / "behavioral_feature_importance_gain.csv", index=False
    )
    (MODEL_DIRECTORY / "behavioral_training_history.json").write_text(
        json.dumps(evaluation_history, indent=2), encoding="utf-8"
    )
    (MODEL_DIRECTORY / "behavioral_feature_list.json").write_text(
        json.dumps(
            {
                "base_features": metadata["base_features"],
                "output/data/paysim/behavioral": metadata["output/data/paysim/behavioral"],
                "model_numerical_features": numerical_features,
                "type_categories_fit_on_train": type_categories,
                "excluded_from_model": metadata["excluded_from_model"],
                "scale_pos_weight_train_only": scale_pos_weight,
                "xgboost_parameters": parameters,
                "best_iteration_from_validation": int(best_iteration),
                "frozen_validation_threshold": frozen_threshold,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nBehavioral validation metrics:")
    for name, value in validation_metrics.items():
        print(f"{name:45}: {value:.6f}" if isinstance(value, float) else f"{name:45}: {value}")
    print(f"\nArtifacts saved to: {MODEL_DIRECTORY}")


if __name__ == "__main__":
    main()
