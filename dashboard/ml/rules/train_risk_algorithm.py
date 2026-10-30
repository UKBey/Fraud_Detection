"""Fit a common reference scorer and select its threshold on validation only."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from rules.risk_adapters import load, ROOT
from rules.risk_algorithm import fit_supervised, supervised_scores
from legacy.train_ieee_cis import scores


def train(out, dataset, root=ROOT, threshold=None):
    print(f"Loading {dataset} for training-based risk scoring...", flush=True)
    features, labels, masks, context = load(dataset, root)
    train_mask, val_mask, test_mask = (masks[name] for name in ("train", "validation", "test"))
    reference = fit_supervised(features.loc[train_mask].to_numpy(), labels[train_mask])
    val_scores = supervised_scores(features.loc[val_mask].to_numpy(), reference)
    if threshold is None:
        precision, recall, thresholds = precision_recall_curve(labels[val_mask], val_scores)
        f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
        threshold = float(thresholds[np.argmax(f1)])
        threshold_source = "validation_f1"
    else:
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Risk threshold must be between 0 and 1.")
        threshold, threshold_source = float(threshold), "manual"
    probabilities = supervised_scores(features.loc[test_mask].to_numpy(), reference)
    validation = scores(labels[val_mask], val_scores, threshold, "validation")
    validation["decision_threshold"] = threshold
    metrics = scores(labels[test_mask], probabilities, threshold, "test")
    metrics.update(decision_threshold=threshold, threshold_source=threshold_source, threshold_was_optimized_on_test=False, score_kind="relative_risk_not_probability")
    if threshold_source == "validation_f1":
        metrics["frozen_validation_threshold"] = threshold
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    split_info = {name: {"rows": int(mask.sum()), "fraud_rows": int(labels[mask].sum()), "first_step": int(context.loc[mask, "step"].min()), "last_step": int(context.loc[mask, "step"].max())} for name, mask in masks.items()}
    config = {"parameters": {"method": "smoothed_feature_evidence_v2", "reference": "labeled_train_only", "threshold": threshold, "threshold_source": threshold_source, "score": "relative risk, not a calibrated fraud probability"}, "features": features.columns.tolist(), "splits": split_info, "importance_kind": "none", "dataset": dataset}
    for name, obj in (("risk_model.json", {"version": 2, "reference": reference, "features": features.columns.tolist(), "threshold": threshold}), ("risk_config.json", config), ("risk_validation_metrics.json", validation), ("risk_test_metrics.json", metrics), ("risk_training_history.json", {})):
        (out / name).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    test = context.loc[test_mask].copy().reset_index(drop=True)
    test.insert(0, "row", np.arange(len(test)))
    test["label"] = labels[test_mask]
    test["probability"] = probabilities.astype(np.float64)
    test.to_csv(out / "test_predictions.csv", index=False)
    print(f"Risk algorithm completed: F1={metrics['f1_score']:.4f}", flush=True)
    return out / "risk_test_metrics.json"
