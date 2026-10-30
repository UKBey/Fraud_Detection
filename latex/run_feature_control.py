"""One PAYSim XGBoost run with exactly the common algorithm's adapter matrix."""
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import precision_recall_curve
import xgboost as xgb

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent / "dashboard/ml"))
from rules.risk_adapters import load
from legacy.train_ieee_cis import scores


def main():
    print("Loading the common PAYSim adapter...", flush=True)
    features, labels, masks, _ = load("paysim")
    assert len(features.columns) == 7
    weight = float((masks["train"].sum() - labels[masks["train"]].sum()) / labels[masks["train"]].sum())
    params = {"objective": "binary:logistic", "eval_metric": "aucpr", "tree_method": "hist",
              "max_depth": 6, "min_child_weight": 5, "learning_rate": .05,
              "subsample": .8, "colsample_bytree": .8, "scale_pos_weight": weight,
              "seed": 42, "nthread": 8}
    train = xgb.QuantileDMatrix(features.loc[masks["train"]], label=labels[masks["train"]])
    validation = xgb.QuantileDMatrix(features.loc[masks["validation"]], label=labels[masks["validation"]], ref=train)
    model = xgb.train(params, train, num_boost_round=300, evals=[(validation, "validation")],
                      early_stopping_rounds=50, verbose_eval=50)
    best = model.best_iteration + 1
    val_scores = model.predict(validation, iteration_range=(0, best))
    p, r, thresholds = precision_recall_curve(labels[masks["validation"]], val_scores)
    f1 = 2*p[:-1]*r[:-1] / np.maximum(p[:-1]+r[:-1], 1e-12)
    threshold = float(thresholds[np.argmax(f1)])
    test_scores = model.predict(xgb.DMatrix(features.loc[masks["test"]]), iteration_range=(0, best))
    metrics = scores(labels[masks["test"]], test_scores, threshold, "test")
    result = {"generated_utc": datetime.now(timezone.utc).isoformat(), "features": list(features.columns),
              "parameters": params, "round_limit": 300, "early_stopping_rounds": 50,
              "best_iteration": best, "threshold": threshold, "threshold_source": "validation_f1",
              "metrics": metrics, "validation": scores(labels[masks["validation"]], val_scores, threshold, "validation"),
              "limitations": "One predefined configuration; feature-matched but not training-budget-matched. No seed repeats or test tuning."}
    assert metrics["test_rows"] == 89466 and metrics["test_fraud_rows"] == 1252
    (BASE / "generated/controlled_paysim.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
