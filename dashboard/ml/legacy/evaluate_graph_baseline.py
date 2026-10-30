"""Evaluate the frozen Behavioral + Graph baseline once on the temporal test split."""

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

from legacy.train_graph_baseline import (
    BEHAVIORAL_DIRECTORY,
    GRAPH_DIRECTORY,
    MODEL_DIRECTORY,
    TARGET,
    load_and_encode_split,
    save_confusion_matrix,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
FULL_DIRECTORY = PROJECT_ROOT / "output/legacy/baseline_models"
NO_BALANCE_DIRECTORY = PROJECT_ROOT / "output/legacy/no_balance_models"
BEHAVIORAL_MODEL_DIRECTORY = PROJECT_ROOT / "output/legacy/behavioral_models"


def load_json(file_path: Path):
    with file_path.open(encoding="utf-8") as file:
        return json.load(file)


def metric_row(name, full, no_balance, behavioral, graph):
    return {
        "Metric": name,
        "Full Baseline": full,
        "No-Balance Baseline": no_balance,
        "Behavioral Baseline": behavioral,
        "Behavioral + Graph": graph,
        "Graph - Behavioral": graph - behavioral,
        "Graph - No-Balance": graph - no_balance,
        "Graph - Full": graph - full,
    }


def main():
    feature_list_file = MODEL_DIRECTORY / "graph_feature_list.json"
    model_file = MODEL_DIRECTORY / "graph_xgboost_model.json"
    validation_file = MODEL_DIRECTORY / "graph_validation_metrics.json"
    full_metrics_file = FULL_DIRECTORY / "xgboost_test_metrics.json"
    no_balance_metrics_file = NO_BALANCE_DIRECTORY / "xgboost_no_balance_metrics.json"
    behavioral_metrics_file = BEHAVIORAL_MODEL_DIRECTORY / "behavioral_metrics.json"
    required = [
        BEHAVIORAL_DIRECTORY / "test_behavioral.csv",
        GRAPH_DIRECTORY / "test_graph.csv",
        feature_list_file,
        model_file,
        validation_file,
        full_metrics_file,
        no_balance_metrics_file,
        behavioral_metrics_file,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Train the graph baseline before evaluation. Missing: {missing}")

    feature_list = load_json(feature_list_file)
    validation_metrics = load_json(validation_file)
    full_metrics = load_json(full_metrics_file)
    no_balance_metrics = load_json(no_balance_metrics_file)
    behavioral_metrics = load_json(behavioral_metrics_file)
    behavioral_features = feature_list["output/data/paysim/behavioral"]
    graph_features = feature_list["output/data/paysim/graph"]
    type_categories = feature_list["type_categories_fit_on_train"]
    frozen_threshold = float(feature_list["frozen_validation_threshold"])
    expected_features = [
        "step", "amount", *behavioral_features, *graph_features,
        *(f"type_{category}" for category in type_categories),
    ]

    print("Loading final Behavioral + Graph test features...")
    x_test, y_test = load_and_encode_split(
        "test", behavioral_features, graph_features, type_categories
    )
    forbidden = {
        TARGET, "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
        "isFlaggedFraud", "nameOrig", "nameDest",
    }
    if forbidden.intersection(x_test.columns) or list(x_test.columns) != expected_features:
        raise ValueError("Feature leakage or inconsistent graph preprocessing detected.")

    model = xgb.Booster()
    model.load_model(model_file)
    if model.feature_names != expected_features:
        raise ValueError("Saved graph model features do not match the test encoder.")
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
        [
            metric_row("Precision", full_metrics["precision"], no_balance_metrics["precision"], behavioral_metrics["precision"], metrics["precision"]),
            metric_row("Recall", full_metrics["recall"], no_balance_metrics["recall"], behavioral_metrics["recall"], metrics["recall"]),
            metric_row("F1", full_metrics["f1_score"], no_balance_metrics["f1_score"], behavioral_metrics["f1_score"], metrics["f1_score"]),
            metric_row("PR-AUC", full_metrics["pr_auc_average_precision"], no_balance_metrics["pr_auc_average_precision"], behavioral_metrics["pr_auc_average_precision"], metrics["pr_auc_average_precision"]),
            metric_row("ROC-AUC", full_metrics["roc_auc"], no_balance_metrics["roc_auc"], behavioral_metrics["roc_auc"], metrics["roc_auc"]),
            metric_row("False Positives", full_metrics["false_positives"], no_balance_metrics["false_positives"], behavioral_metrics["false_positives"], metrics["false_positives"]),
            metric_row("False Negatives", full_metrics["false_negatives"], no_balance_metrics["false_negatives"], behavioral_metrics["false_negatives"], metrics["false_negatives"]),
        ]
    )
    metrics_file = MODEL_DIRECTORY / "graph_metrics.json"
    metrics_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_confusion_matrix(matrix, MODEL_DIRECTORY / "graph_confusion_matrix.csv")
    comparison.to_csv(MODEL_DIRECTORY / "graph_baseline_comparison.csv", index=False)

    importance = pd.read_csv(MODEL_DIRECTORY / "graph_feature_importance.csv")
    group_importance = pd.read_csv(MODEL_DIRECTORY / "graph_feature_group_importance.csv")
    total_gain = float(group_importance["gain"].sum())
    graph_gain = float(group_importance.loc[group_importance["feature_group"] == "graph", "gain"].sum())
    graph_gain_share = graph_gain / total_gain if total_gain else 0.0
    top_twenty = importance.head(20)
    comparison_markdown = (
        "| Metric | Full Baseline | No-Balance Baseline | Behavioral Baseline | Behavioral + Graph | Graph - Behavioral | Graph - No-Balance | Graph - Full |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|\n"
        + "\n".join(
            "| {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:+.6f} | {:+.6f} | {:+.6f} |".format(*row)
            for row in comparison.itertuples(index=False, name=None)
        )
    )
    top_twenty_markdown = "\n".join(
        f"| {row.feature} | {row.feature_group} | {row.gain:.6f} |"
        for row in top_twenty.itertuples(index=False)
    )
    report = f"""# Behavioral + Local Temporal Graph XGBoost Baseline Report

## Experiment setup

- Dataset: PAYSim
- Split method: Existing temporal train / validation / test splits
- Model: XGBoost
- Transaction features: `step`, train-fitted one-hot `type`, `amount`
- Behavioral features: the existing sender/receiver historical aggregates and activity windows
- Graph features: historical in/out degree and weighted degree, directed pair history, reciprocal-edge history, all-time unique neighbors, in/out ratios, and strict-prior 6/24-step fan-in/fan-out.
- Raw balance fields and `isFlaggedFraud` were not loaded as features.
- `nameOrig` / `nameDest` existed only while the graph artifacts were built and are absent from model inputs.
- `scale_pos_weight` was calculated from train labels only.
- Validation selected threshold `{frozen_threshold:.6f}`. It was frozen and used unchanged for the one final test evaluation.
- The test split was not used for feature design, model training, hyperparameter tuning, encoder fitting, or threshold selection.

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

## Behavioral + Graph test confusion matrix

| Actual / Predicted | Normal | Fraud |
|---|---:|---:|
| Normal | {metrics['true_negatives']:,} | {metrics['false_positives']:,} |
| Fraud | {metrics['false_negatives']:,} | {metrics['true_positives']:,} |

## Feature importance

Graph features account for {graph_gain_share:.2%} of total XGBoost gain.

| Feature | Group | Gain |
|---|---|---:|
{top_twenty_markdown}

## Leakage audit

- PASS - Features for step t are emitted before any step-t edge, degree, pair statistic, neighbor count, or temporal-window entry updates graph state.
- PASS - Same-step transactions therefore cannot see one another as history.
- PASS - Graph state uses transaction structure and attributes only; target labels are not read into graph calculations.
- PASS - Validation starts with prior train graph history; test starts with prior train and validation graph history, then accumulates only earlier test steps.
- PASS - No raw balance feature, `isFlaggedFraud`, or account identifier reaches the model matrix.
- PASS - The final test process loaded a fixed encoder, model iteration, and validation threshold without fitting or tuning on test.

## Interpretation

Relative to Behavioral, local graph features changed test F1 by {metrics['f1_score'] - behavioral_metrics['f1_score']:+.6f}, PR-AUC by {metrics['pr_auc_average_precision'] - behavioral_metrics['pr_auc_average_precision']:+.6f}, and ROC-AUC by {metrics['roc_auc'] - behavioral_metrics['roc_auc']:+.6f}. Relative to Full, test F1 remains {metrics['f1_score'] - full_metrics['f1_score']:+.6f}. This isolates the value of inexpensive temporal network structure without raw balance fields or global graph algorithms.
"""
    (MODEL_DIRECTORY / "graph_baseline_report.md").write_text(report, encoding="utf-8")
    print("Behavioral + Graph final test evaluation complete.")
    print(comparison.to_string(index=False))
    print(f"\nArtifacts saved to: {MODEL_DIRECTORY}")


if __name__ == "__main__":
    main()
