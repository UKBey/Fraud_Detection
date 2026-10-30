"""Compute threshold and error summaries from recorded test predictions."""
import csv
import math


def analyze(path, threshold, filters=None, time_bucket=24):
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Eşik 0 ile 1 arasında olmalı.")
    counts = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    groups = {"type": {}, "amount": {}, "time": {}}
    filters = filters or {}
    cases = []
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            amount, step = float(row["amount"]) if row["amount"] else None, int(row["step"])
            if (filters.get("type") and row["type"] != filters["type"]) or (amount is None and ("min_amount" in filters or "max_amount" in filters)) or (amount is not None and (amount < filters.get("min_amount", 0) or amount > filters.get("max_amount", math.inf))) or step < filters.get("min_step", 0) or step > filters.get("max_step", math.inf):
                continue
            label, predicted = int(row["label"]), float(row["probability"]) >= threshold
            outcome = ("tp" if predicted else "fn") if label else ("fp" if predicted else "tn")
            counts[outcome] += 1
            if outcome in ("fp", "fn") and filters.get("error", "all") in ("all", outcome) and len(cases) < 50:
                cases.append({"row": int(row["row"]), "step": step, "type": row["type"], "amount": amount,
                              "probability": float(row["probability"]), "outcome": outcome})
            amount_group = "Tutar yok" if amount is None else next((title for limit, title in ((1000, "0–1 bin"), (10000, "1–10 bin"), (100000, "10–100 bin"), (1000000, "100 bin–1 milyon")) if amount < limit), "1 milyon+")
            time_group = f"{(step // time_bucket) * time_bucket}–{(step // time_bucket) * time_bucket + time_bucket - 1}"
            for dimension, key in (("type", row["type"]), ("amount", amount_group), ("time", time_group)):
                bucket = groups[dimension].setdefault(key, {"name": key, "total": 0, "fraud": 0, "fp": 0, "fn": 0})
                bucket["total"] += 1
                bucket["fraud"] += label
                bucket["fp"] += outcome == "fp"
                bucket["fn"] += outcome == "fn"
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    return {"threshold": threshold, **counts, "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0,
            "groups": {key: list(values.values()) for key, values in groups.items()}, "cases": cases}
