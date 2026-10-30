"""Dataset-independent reference and supervised evidence scoring."""
import numpy as np


def fit_reference(normal):
    normal = np.asarray(normal, dtype=np.float32)
    if normal.ndim != 2 or not normal.shape[0] or not normal.shape[1]:
        raise ValueError("Normal reference data must contain rows and features.")
    reference = []
    ranks = np.linspace(0, 1, 101)
    for column in normal.T:
        values = column[np.isfinite(column)]
        if not len(values):
            reference.append(None)
            continue
        center = float(np.median(values))
        quantiles = np.quantile(np.abs(values - center), ranks)
        unique, indices = np.unique(quantiles, return_index=True)
        reference.append({"center": center, "distance": unique.tolist(), "ranks": ranks[indices].tolist()})
    if not any(item is not None for item in reference):
        raise ValueError("No usable normal-reference features.")
    return reference


def risk_scores(values, reference):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != len(reference):
        raise ValueError("Features do not match the fitted reference.")
    deviations = np.zeros(values.shape, dtype=np.float32)
    available = np.zeros(len(values), dtype=np.int32)
    for i, item in enumerate(reference):
        if item is None:
            continue
        valid = np.isfinite(values[:, i])
        distance = np.abs(values[valid, i] - item["center"])
        deviations[valid, i] = np.interp(distance, item["distance"], item["ranks"], left=0, right=1)
        available += valid
    k = min(3, len(reference))
    top = np.partition(deviations, -k, axis=1)[:, -k:]
    return top.sum(axis=1) / np.maximum(1, np.minimum(available, k))


def fit_supervised(values, labels):
    """Fit smoothed per-feature evidence from labeled training rows only."""
    values = np.asarray(values, dtype=np.float32)
    labels = np.asarray(labels)
    if values.ndim != 2 or len(values) != len(labels) or values.shape[1] == 0 or set(np.unique(labels)) != {0, 1}:
        raise ValueError("Training data needs numeric features and both labeled classes.")
    reference = []
    for column in values.T:
        normal = column[(labels == 0) & np.isfinite(column)]
        if not len(normal):
            reference.append(None)
            continue
        edges = np.unique(np.quantile(normal, np.linspace(.1, .9, 9)))
        bins = np.searchsorted(edges, np.nan_to_num(column, nan=0), side="right")
        bins[~np.isfinite(column)] = len(edges) + 1
        size = len(edges) + 2
        normal_counts = np.bincount(bins[labels == 0], minlength=size).astype(float) + 10
        fraud_counts = np.bincount(bins[labels == 1], minlength=size).astype(float) + 10
        normal_rates = normal_counts / normal_counts.sum()
        fraud_rates = fraud_counts / fraud_counts.sum()
        evidence = np.clip(np.log(fraud_rates / normal_rates), -5, 5)
        weight = float(np.abs(fraud_rates - normal_rates).sum() / 2)
        reference.append({"edges": edges.tolist(), "evidence": evidence.tolist(), "weight": weight})
    if not any(item is not None for item in reference):
        raise ValueError("No usable training features.")
    return reference


def supervised_scores(values, reference):
    """Combine training-derived directional evidence into an uncalibrated risk score."""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != len(reference):
        raise ValueError("Features do not match the fitted reference.")
    evidence = np.zeros(len(values), dtype=np.float64)
    total_weight = sum(item["weight"] for item in reference if item is not None)
    if total_weight == 0:
        return np.full(len(values), 0.5)
    for i, item in enumerate(reference):
        if item is None or item["weight"] == 0:
            continue
        column = values[:, i]
        bins = np.searchsorted(item["edges"], np.nan_to_num(column, nan=0), side="right")
        bins[~np.isfinite(column)] = len(item["edges"]) + 1
        evidence += np.asarray(item["evidence"])[bins] * item["weight"]
    evidence = np.clip(evidence / total_weight, -20, 20)
    return 1 / (1 + np.exp(-evidence))
