"""Final frozen-threshold temporal test evaluation for the GraphSAGE baseline."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from gnn.graphsage_model import build_graphsage_model
from gnn.graphsage_utils import (
    MODEL_DIRECTORY,
    batch_edge_attributes,
    classification_metrics,
    load_graph_data,
    load_json,
    load_transaction_split,
    make_temporal_link_loader,
    require_gnn_dependencies,
    save_confusion_matrix,
    select_device,
)


from gnn.graphsage_utils import PROJECT_ROOT
FULL_DIRECTORY = PROJECT_ROOT / "output/legacy/baseline_models"
NO_BALANCE_DIRECTORY = PROJECT_ROOT / "output/legacy/no_balance_models"
BEHAVIORAL_DIRECTORY = PROJECT_ROOT / "output/legacy/behavioral_models"
GRAPH_XGBOOST_DIRECTORY = PROJECT_ROOT / "output/legacy/graph_baseline_models"


def predict(model, loader, transaction_split, device, torch):
    model.eval()
    probabilities, labels, indices = [], [], []
    with torch.no_grad():
        for batch in loader:
            attributes = batch_edge_attributes(transaction_split, batch.input_id, device, torch)
            batch = batch.to(device)
            probabilities.append(torch.sigmoid(model(batch, attributes)).cpu().numpy())
            labels.append(batch.edge_label.detach().cpu().numpy())
            indices.append(batch.input_id.detach().cpu().numpy())
    order = np.concatenate(indices)
    if len(order) != transaction_split["rows"] or not np.array_equal(np.sort(order), np.arange(len(order))):
        raise ValueError("Test predictions do not cover every transaction exactly once.")
    probabilities = np.concatenate(probabilities)[np.argsort(order)]
    labels = np.concatenate(labels)[np.argsort(order)].astype(np.uint8, copy=False)
    return probabilities, labels


def main():
    torch, Data, LinkNeighborLoader = require_gnn_dependencies()
    checkpoint_file = MODEL_DIRECTORY / "best_graphsage_model.pt"
    threshold_file = MODEL_DIRECTORY / "graphsage_selected_threshold.json"
    required = [
        checkpoint_file,
        threshold_file,
        FULL_DIRECTORY / "xgboost_test_metrics.json",
        NO_BALANCE_DIRECTORY / "xgboost_no_balance_metrics.json",
        BEHAVIORAL_DIRECTORY / "behavioral_metrics.json",
        GRAPH_XGBOOST_DIRECTORY / "graph_metrics.json",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Required trained GraphSAGE or baseline artifacts are missing: {missing}")
    checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
    device = select_device(checkpoint["config"], torch)
    data, metadata = load_graph_data(torch, Data)
    test_split = load_transaction_split("test", torch)
    test_loader = make_temporal_link_loader(data, test_split, checkpoint["config"], LinkNeighborLoader, shuffle=False)
    model = build_graphsage_model(
        checkpoint["node_feature_dim"], checkpoint["transaction_feature_dim"], checkpoint["config"]
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    threshold = float(load_json(threshold_file)["decision_threshold"])
    probabilities, labels = predict(model, test_loader, test_split, device, torch)
    metrics, matrix = classification_metrics(labels, probabilities, threshold, "test")
    metrics.update(
        {
            "best_epoch_from_validation": checkpoint["best_epoch"],
            "frozen_validation_threshold": threshold,
            "threshold_was_optimized_on_test": False,
            "pos_weight_train_only": checkpoint["pos_weight_train_only"],
        }
    )
    (MODEL_DIRECTORY / "graphsage_test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_confusion_matrix(matrix, MODEL_DIRECTORY / "graphsage_test_confusion_matrix.csv")
    np.savez_compressed(
        MODEL_DIRECTORY / "graphsage_test_probabilities.npz",
        probabilities=probabilities,
        labels=labels,
    )

    no_balance = load_json(NO_BALANCE_DIRECTORY / "xgboost_no_balance_metrics.json")
    behavioral = load_json(BEHAVIORAL_DIRECTORY / "behavioral_metrics.json")
    graph_xgboost = load_json(GRAPH_XGBOOST_DIRECTORY / "graph_metrics.json")
    rows = [
        ("Precision", "precision"), ("Recall", "recall"), ("F1", "f1_score"),
        ("PR-AUC", "pr_auc_average_precision"), ("ROC-AUC", "roc_auc"),
        ("False Positives", "false_positives"), ("False Negatives", "false_negatives"),
    ]
    comparison = pd.DataFrame(
        {
            "Metric": [name for name, _ in rows],
            "No-Balance": [no_balance[key] for _, key in rows],
            "Behavioral": [behavioral[key] for _, key in rows],
            "Behavioral + Graph": [graph_xgboost[key] for _, key in rows],
            "GraphSAGE": [metrics[key] for _, key in rows],
        }
    )
    comparison["GraphSAGE - Behavioral + Graph"] = comparison["GraphSAGE"] - comparison["Behavioral + Graph"]
    comparison.to_csv(MODEL_DIRECTORY / "graphsage_baseline_comparison.csv", index=False)
    table = "\n".join(
        "| {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:+.6f} |".format(*row)
        for row in comparison.itertuples(index=False, name=None)
    )
    report = f"""# Temporal GraphSAGE Transaction Fraud Baseline

- Dataset: PAYSim
- Model: two-stage GraphSAGE node encoder plus directed transaction MLP classifier
- Node input: constant 1.0 only; it cannot encode future account aggregates.
- Transaction classifier inputs: sender embedding, receiver embedding, train-normalized log amount, train-fitted transaction type encoding, and train-scaled step.
- Sampling: PyG `LinkNeighborLoader` uses integer query time floor(t-0.5)=t-1 and message times <= t-1, excluding current, same-step, and future edges.
- The threshold `{threshold:.6f}` was selected on validation at epoch {checkpoint['best_epoch']} and was not changed on test.
- `pos_weight` `{checkpoint['pos_weight_train_only']:.6f}` was calculated from train labels only.

## Final test comparison

| Metric | No-Balance | Behavioral | Behavioral + Graph | GraphSAGE | GraphSAGE - Behavioral + Graph |
|---|---:|---:|---:|---:|---:|
{table}

## GraphSAGE confusion matrix

| Actual / Predicted | Normal | Fraud |
|---|---:|---:|
| Normal | {metrics['true_negatives']:,} | {metrics['false_positives']:,} |
| Fraud | {metrics['false_negatives']:,} | {metrics['true_positives']:,} |

## Leakage audit

- PASS - Future, same-step, and labelled transaction edges are excluded by strict temporal neighbor sampling.
- PASS - `isFraud` is only a supervised edge label, never a node/edge feature or sampler attribute.
- PASS - Balance fields, `isFlaggedFraud`, and account names are absent from model inputs.
- PASS - Test was used only after the best validation checkpoint and frozen validation threshold were loaded.
"""
    (MODEL_DIRECTORY / "graphsage_report.md").write_text(report, encoding="utf-8")
    print(comparison.to_string(index=False))
    print(f"GraphSAGE final test artifacts saved to: {MODEL_DIRECTORY}")


if __name__ == "__main__":
    main()
