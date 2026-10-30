"""Train the Behavioral + local temporal Graph XGBoost baseline."""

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
BEHAVIORAL_DIRECTORY = PROJECT_ROOT / "output/data/paysim/behavioral"
GRAPH_DIRECTORY = PROJECT_ROOT / "output/data/paysim/graph"
FULL_MODEL_DIRECTORY = PROJECT_ROOT / "output/legacy/baseline_models"
MODEL_DIRECTORY = PROJECT_ROOT / "output/legacy/graph_baseline_models"
TARGET = "isFraud"


def load_json(file_path: Path):
    with file_path.open(encoding="utf-8") as file:
        return json.load(file)


def load_and_encode_split(split_name, behavioral_features, graph_features, type_categories):
    """Join aligned artifacts and one-hot encode type using train-only categories."""
    behavioral_file = BEHAVIORAL_DIRECTORY / f"{split_name}_behavioral.csv"
    graph_file = GRAPH_DIRECTORY / f"{split_name}_graph.csv"
    behavioral_numeric = ["step", "amount", *behavioral_features]
    behavioral_columns = [*behavioral_numeric, "type", TARGET]
    behavioral_dtypes = {feature: "float32" for feature in behavioral_numeric}
    behavioral_dtypes.update({"step": "uint16", "type": "category", TARGET: "uint8"})
    graph_dtypes = {feature: "float32" for feature in graph_features}
    graph_dtypes.update({"step": "uint16", "type": "category", "amount": "float32", TARGET: "uint8"})

    behavioral = pd.read_csv(behavioral_file, usecols=behavioral_columns, dtype=behavioral_dtypes)
    graph = pd.read_csv(
        graph_file,
        usecols=["step", "type", "amount", *graph_features, TARGET],
        dtype=graph_dtypes,
    )
    if len(behavioral) != len(graph):
        raise ValueError(f"{split_name} behavioral and graph row counts do not match.")
    for column in ("step", "type", "amount", TARGET):
        if not behavioral[column].reset_index(drop=True).equals(graph[column].reset_index(drop=True)):
            raise ValueError(f"{split_name} artifacts are not row-aligned at column {column}.")

    behavioral["type"] = pd.Categorical(behavioral["type"], categories=type_categories)
    type_columns = [f"type_{category}" for category in type_categories]
    encoded_type = pd.get_dummies(behavioral["type"], prefix="type", dtype=np.uint8)
    encoded_type = encoded_type.reindex(columns=type_columns, fill_value=0)
    features = pd.concat(
        [behavioral[behavioral_numeric], graph[graph_features], encoded_type], axis=1
    )
    labels = behavioral[TARGET].to_numpy(dtype=np.uint8, copy=False)
    del behavioral, graph, encoded_type
    return features, labels


def find_best_f1_threshold(labels, probabilities):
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


def save_confusion_matrix(matrix, file_path):
    pd.DataFrame(
        matrix,
        index=["actual_normal", "actual_fraud"],
        columns=["predicted_normal", "predicted_fraud"],
    ).to_csv(file_path)


def main():
    behavioral_metadata_file = BEHAVIORAL_DIRECTORY / "behavioral_feature_metadata.json"
    graph_metadata_file = GRAPH_DIRECTORY / "graph_feature_metadata.json"
    full_config_file = FULL_MODEL_DIRECTORY / "feature_configuration.json"
    required_files = [
        behavioral_metadata_file,
        graph_metadata_file,
        full_config_file,
        BEHAVIORAL_DIRECTORY / "train_behavioral.csv",
        BEHAVIORAL_DIRECTORY / "validation_behavioral.csv",
        GRAPH_DIRECTORY / "train_graph.csv",
        GRAPH_DIRECTORY / "validation_graph.csv",
    ]
    missing = [str(path) for path in required_files if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Build graph artifacts before training. Missing: {missing}")

    behavioral_metadata = load_json(behavioral_metadata_file)
    graph_metadata = load_json(graph_metadata_file)
    full_config = load_json(full_config_file)
    behavioral_features = behavioral_metadata["output/data/paysim/behavioral"]
    graph_features = graph_metadata["output/data/paysim/graph"]
    type_categories = behavioral_metadata["type_categories_fit_on_train"]
    if type_categories != graph_metadata["type_categories_fit_on_train"]:
        raise ValueError("Train-fitted type categories differ between feature artifacts.")
    MODEL_DIRECTORY.mkdir(exist_ok=True)

    print("Loading train Behavioral + Graph features...")
    x_train, y_train = load_and_encode_split(
        "train", behavioral_features, graph_features, type_categories
    )
    positive_count = int(y_train.sum())
    negative_count = int(len(y_train) - positive_count)
    if positive_count == 0:
        raise ValueError("Train split contains no fraud rows.")
    scale_pos_weight = negative_count / positive_count

    print("Loading validation Behavioral + Graph features...")
    x_validation, y_validation = load_and_encode_split(
        "validation", behavioral_features, graph_features, type_categories
    )
    base_config = full_config["xgboost_config_from_notebook"]
    max_bin = base_config["max_bin"]
    nthread = base_config["nthread"]
    expected_features = [
        "step",
        "amount",
        *behavioral_features,
        *graph_features,
        *(f"type_{category}" for category in type_categories),
    ]
    if list(x_train.columns) != expected_features or list(x_validation.columns) != expected_features:
        raise ValueError("Feature assembly order is inconsistent.")

    print("Building memory-efficient XGBoost matrices...")
    dtrain = xgb.QuantileDMatrix(x_train, label=y_train, max_bin=max_bin, nthread=nthread)
    dvalidation = xgb.QuantileDMatrix(
        x_validation, label=y_validation, max_bin=max_bin, ref=dtrain, nthread=nthread
    )
    del x_train, y_train, x_validation
    gc.collect()
    parameters = {
        "objective": base_config["objective"],
        "eval_metric": base_config["eval_metric"],
        "tree_method": base_config["tree_method"],
        "device": base_config["device"],
        "max_bin": max_bin,
        "max_depth": base_config["max_depth"],
        "min_child_weight": base_config["min_child_weight"],
        "eta": base_config["learning_rate"],
        "subsample": base_config["subsample"],
        "colsample_bytree": base_config["colsample_bytree"],
        "lambda": base_config["reg_lambda"],
        "alpha": base_config["reg_alpha"],
        "scale_pos_weight": scale_pos_weight,
        "seed": base_config["seed"],
        "nthread": nthread,
    }
    history = {}
    print(f"Training Behavioral + Graph baseline with scale_pos_weight={scale_pos_weight:.4f}...")
    model = xgb.train(
        params=parameters,
        dtrain=dtrain,
        num_boost_round=full_config["num_boost_round"],
        evals=[(dtrain, "train"), (dvalidation, "validation")],
        early_stopping_rounds=full_config["early_stopping_rounds"],
        evals_result=history,
        verbose_eval=50,
    )
    best_iteration = model.best_iteration + 1
    probabilities = model.predict(dvalidation, iteration_range=(0, best_iteration))
    threshold, selection_f1 = find_best_f1_threshold(y_validation, probabilities)
    predictions = (probabilities >= threshold).astype(np.uint8)
    matrix = confusion_matrix(y_validation, predictions, labels=[0, 1])
    validation_metrics = classification_metrics(
        y_validation, probabilities, predictions, matrix, "validation"
    )
    validation_metrics.update(
        {
            "best_iteration": int(best_iteration),
            "decision_threshold": threshold,
            "validation_best_f1_during_threshold_selection": selection_f1,
            "scale_pos_weight_train_only": scale_pos_weight,
        }
    )

    gains = model.get_score(importance_type="gain")
    importance = pd.DataFrame(
        {
            "feature": expected_features,
            "gain": [float(gains.get(feature, 0.0)) for feature in expected_features],
        }
    )
    importance["feature_group"] = np.select(
        [
            importance["feature"].isin(["step", "amount"]) | importance["feature"].str.startswith("type_"),
            importance["feature"].isin(behavioral_features),
            importance["feature"].isin(graph_features),
        ],
        ["transaction", "behavioral", "graph"],
        default="unknown",
    )
    importance = importance.sort_values("gain", ascending=False)
    group_importance = importance.groupby("feature_group", as_index=False)["gain"].sum().sort_values("gain", ascending=False)

    model.save_model(MODEL_DIRECTORY / "graph_xgboost_model.json")
    (MODEL_DIRECTORY / "graph_validation_metrics.json").write_text(json.dumps(validation_metrics, indent=2), encoding="utf-8")
    save_confusion_matrix(matrix, MODEL_DIRECTORY / "graph_validation_confusion_matrix.csv")
    importance.to_csv(MODEL_DIRECTORY / "graph_feature_importance.csv", index=False)
    group_importance.to_csv(MODEL_DIRECTORY / "graph_feature_group_importance.csv", index=False)
    (MODEL_DIRECTORY / "graph_training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (MODEL_DIRECTORY / "graph_feature_list.json").write_text(
        json.dumps(
            {
                "base_features": ["step", "type", "amount"],
                "output/data/paysim/behavioral": behavioral_features,
                "output/data/paysim/graph": graph_features,
                "model_numerical_features": ["step", "amount", *behavioral_features, *graph_features],
                "type_categories_fit_on_train": type_categories,
                "excluded_from_model": graph_metadata["excluded_from_model"],
                "scale_pos_weight_train_only": scale_pos_weight,
                "xgboost_parameters": parameters,
                "best_iteration_from_validation": int(best_iteration),
                "frozen_validation_threshold": threshold,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\nBehavioral + Graph validation metrics:")
    for name, value in validation_metrics.items():
        print(f"{name:45}: {value:.6f}" if isinstance(value, float) else f"{name:45}: {value}")
    print(f"\nArtifacts saved to: {MODEL_DIRECTORY}")


if __name__ == "__main__":
    main()
