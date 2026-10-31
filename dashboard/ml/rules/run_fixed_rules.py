"""Predict without labels; optional evaluation reads labels only after export."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from .fixed_rule_adapters import load_features, DATASETS, ROOT
from .fixed_rule_model import predict, policy, THRESHOLD, VERSION


def _evaluation_labels(dataset, context, metadata, root):
    if dataset in ("paysim", "paysim_no_balance"):
        labels = pd.read_csv(root / metadata["source"], usecols=["isFraud"]).isFraud
        return labels.iloc[context.source_row].reset_index(drop=True)
    if dataset == "ieee_cis":
        labels = pd.read_csv(root / metadata["source"], usecols=["TransactionID", "isFraud"])
        if labels.TransactionID.duplicated().any():
            raise ValueError("Duplicate label IDs.")
        return context.transaction_id.map(labels.set_index("TransactionID").isFraud)
    labels = pd.read_csv(root / "datasets/eliptic/elliptic_txs_classes.csv", dtype={"class": "string"})
    if labels.txId.duplicated().any() or not labels['class'].isin(["1", "2", "unknown"]).all():
        raise ValueError("Invalid evaluation classes.")
    classes = context.transaction_id.map(labels.set_index("txId")['class'])
    if classes.isna().any():
        raise ValueError("Missing evaluation class entries.")
    return classes.map({"1": 1, "2": 0})


def run(out, dataset, root=ROOT, split="test", evaluate=False):
    out, root = Path(out), Path(root)
    print(f"Fixed policy: loading {dataset}; no training, no label-dependent threshold...", flush=True)
    features, context, metadata = load_features(dataset, root, split)
    predictions = predict(features)
    exported = pd.concat([context, predictions], axis=1)
    exported.insert(0, "row", np.arange(len(exported)))
    out.mkdir(parents=True, exist_ok=True)
    exported.to_csv(out / "predictions.csv", index=False)
    config = {"parameters": policy(), "inputs": list(features.columns), "adapter": metadata,
              "rows": len(exported), "insufficient_evidence_rows": int((predictions.rules_checked == 0).sum()),
              "limited_graph_evidence_rows": int(predictions.assessment.eq('limited_graph_evidence').sum())}
    for filename, obj in [("rules.fixed_rule_model.json", policy()), ("fixed_config.json", config)]:
        (out / filename).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved {len(exported):,} predictions before any label access.", flush=True)
    if not evaluate:
        return out / "predictions.csv"
    # Evaluation is downstream only: it cannot change policy or predictions.
    labels = _evaluation_labels(dataset, context, metadata, root)
    known = labels.notna()
    if not labels[known].isin([0, 1]).all() or not known.any():
        raise ValueError("Evaluation requires valid known binary labels.")
    if not dataset.startswith("elliptic") and not known.all():
        raise ValueError("Missing evaluation labels.")
    from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
    y = labels[known].to_numpy(dtype=np.uint8)
    score = predictions.loc[known, "risk_score"].to_numpy()
    positive = predictions.loc[known, "predicted_fraud"].to_numpy()
    tn, fp, fn, tp = map(int, confusion_matrix(y, positive, labels=[0, 1]).ravel())
    precision, recall = tp/(tp+fp) if tp+fp else 0., tp/(tp+fn) if tp+fn else 0.
    metrics = {"split": split, f"{split}_rows": len(y), f"{split}_fraud_rows": int(y.sum()),
               "true_positives": tp, "true_negatives": tn, "false_positives": fp, "false_negatives": fn,
               "precision": precision, "recall": recall, "f1_score": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
               "pr_auc_average_precision": float(average_precision_score(y, score)) if y.sum() else 0.,
               "roc_auc": float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else None,
               "decision_threshold": THRESHOLD,
               "threshold_source": "fixed_policy", "threshold_was_optimized_on_test": False,
               "training_performed": False, "score_kind": "manual_risk_not_probability",
               "policy_version": VERSION, "evaluation_role": "development",
               "independent_final_test": False,
               "limited_graph_evidence_rows": int(predictions.loc[known, 'assessment'].eq('limited_graph_evidence').sum()),
               "insufficient_evidence_rows": int((predictions.loc[known, "rules_checked"] == 0).sum())}
    test = exported.loc[known].copy().reset_index(drop=True)
    test['row'] = np.arange(len(test))
    test['label'] = y
    test['probability'] = test.risk_score
    test.to_csv(out / f"{split}_predictions.csv", index=False)
    metric_path = out / f"fixed_{split}_metrics.json"
    metric_path.write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Post-prediction evaluation: F1={metrics['f1_score']:.4f}; policy unchanged.", flush=True)
    return metric_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("all", "validation", "test"), default="test")
    parser.add_argument("--evaluate", action="store_true", help="Read labels AFTER prediction to measure performance")
    args = parser.parse_args()
    run(args.output, args.dataset, split=args.split, evaluate=args.evaluate)
