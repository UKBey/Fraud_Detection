"""Run one selected model in an isolated result directory."""
from __future__ import annotations

import json
import csv
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def save(run_dir, record):
    temp = run_dir / "run.tmp"
    temp.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    from prediction_artifacts import replace_file
    replace_file(temp,run_dir / "run.json")


def execute(run_dir, record):
    if record.get('kind')=='ensemble':
        from ensemble import run
        return run(run_dir/'artifacts',record)
    if record.get('catalog_version') == 2:
        from training import train
        return train(run_dir/'artifacts',record['dataset'],record['model'],record['parameters'])
    model = record["model"]
    params = record["parameters"]
    out = run_dir / "artifacts"
    out.mkdir(exist_ok=True)
    if model == "risk_rules":
        from rules.train_risk_algorithm import train
        return train(out, record["dataset"], threshold=params.get("threshold"))
    if model == "fixed_rules":
        from rules.run_fixed_rules import run
        return run(out, record["dataset"], evaluate=True)
    if model.startswith("elliptic_"):
        from legacy.train_elliptic import train
        return train(out, params, model, dataset=record["dataset"])
    if model == "ieee_lightgbm_extended":
        from legacy.train_ieee_extended import train
        return train(out, params)
    if model in ("ieee_xgboost", "ieee_logistic", "ieee_forest", "ieee_behavioral", "ieee_graph", "ieee_graphsage", "ieee_catboost", "ieee_lightgbm"):
        from legacy.train_ieee_cis import train
        return train(out, params, model_kind=model)
    if model in ("paysim_logistic", "paysim_forest", "paysim_catboost", "paysim_lightgbm"):
        from legacy.train_paysim_models import train
        return train(out, params, model_kind=model)
    if model == "graphsage":
        import gnn.graphsage_utils as graphsage_utils
        import legacy.train_graphsage as train_graphsage
        import legacy.evaluate_graphsage as evaluate_graphsage
        from gnn.graphsage_config import default_config
        from gnn.gnn_runtime import preflight, prepared_data_complete

        preflight()
        if not prepared_data_complete():
            raise FileNotFoundError("Eski GraphSAGE hazırlık dosyaları eksik. Dashboard kataloğundan yeni bir çalışma başlatın.")
        config = default_config()
        config.update(epochs=params["epochs"], batch_size=params["batch_size"], device=params["device"],
                      neighbor_sizes=[10, 5], hidden_dim=params["hidden_dim"])
        train_graphsage.MODEL_DIRECTORY = out
        train_graphsage.GRAPHSAGE_CONFIG = config
        train_graphsage.main()
        evaluate_graphsage.MODEL_DIRECTORY = out
        evaluate_graphsage.main()
        return out / "graphsage_test_metrics.json"

    base_config = json.loads((ROOT / "output/legacy/baseline_models/feature_configuration.json").read_text(encoding="utf-8"))
    base_config["num_boost_round"] = params["rounds"]
    base_config["early_stopping_rounds"] = params["early_stopping"]
    base_config["xgboost_config_from_notebook"].update(max_depth=params["max_depth"], learning_rate=params["learning_rate"], device=params["device"])
    config_dir = run_dir / "input_config"
    config_dir.mkdir(exist_ok=True)
    config_path = config_dir / "feature_configuration.json"
    config_path.write_text(json.dumps(base_config, indent=2), encoding="utf-8")

    if model == "full":
        import legacy.train_xgboost_baseline as train
        import legacy.evaluate_xgboost_test as evaluate
        train.MODEL_DIRECTORY = out
        train.XGBOOST_CONFIG = {**base_config["xgboost_config_from_notebook"], "scale_pos_weight": None}
        train.NUM_BOOST_ROUND = params["rounds"]
        train.EARLY_STOPPING_ROUNDS = params["early_stopping"]
        train.main()
        evaluate.MODEL_DIRECTORY = out
        evaluate.MODEL_FILE = out / "xgboost_baseline.json"
        evaluate.FEATURE_CONFIG_FILE = out / "feature_configuration.json"
        evaluate.VALIDATION_METRICS_FILE = out / "validation_metrics.json"
        evaluate.VALIDATION_MATRIX_FILE = out / "validation_confusion_matrix.csv"
        validation = json.loads(evaluate.VALIDATION_METRICS_FILE.read_text(encoding="utf-8"))
        evaluate.FROZEN_VALIDATION_THRESHOLD = float(validation["decision_threshold"])
        evaluate.evaluate_test_set()
        return out / "xgboost_test_metrics.json"
    if model == "no_balance":
        import legacy.train_xgboost_no_balance_baseline as train
        train.MODEL_DIRECTORY = out
        train.FULL_FEATURE_CONFIG_FILE = config_path
        train.main()
        return out / "xgboost_no_balance_metrics.json"
    if model == "behavioral":
        import legacy.train_behavioral_xgboost as train
        train.MODEL_DIRECTORY = out
        train.FULL_FEATURE_CONFIG_FILE = config_path
        train.main()
        import legacy.evaluate_behavioral_baseline as evaluate
        evaluate.MODEL_DIRECTORY = out
        evaluate.FEATURE_LIST_FILE = out / "behavioral_feature_list.json"
        evaluate.MODEL_FILE = out / "behavioral_xgboost_model.json"
        evaluate.VALIDATION_METRICS_FILE = out / "behavioral_validation_metrics.json"
        evaluate.main()
        return out / "behavioral_metrics.json"
    if model == "graph":
        import legacy.train_graph_baseline as train
        train.MODEL_DIRECTORY = out
        train.FULL_MODEL_DIRECTORY = config_dir
        train.main()
        import legacy.evaluate_graph_baseline as evaluate
        evaluate.MODEL_DIRECTORY = out
        evaluate.main()
        return out / "graph_metrics.json"
    raise ValueError("Unknown model")


def save_predictions(run_dir, model, metrics):
    import numpy as np

    out = run_dir / "artifacts"
    scores_path = out / ("graphsage_test_probabilities.npz" if model == "graphsage" else "test_probabilities.npz")
    source = ROOT / "output/data/paysim/splits/test.csv"
    with np.load(scores_path) as scores, source.open(encoding="utf-8", newline="") as stream, \
         (out / "test_predictions.csv").open("w", encoding="utf-8", newline="") as output:
        probabilities, labels = scores["probabilities"], scores["labels"]
        if len(probabilities) != metrics["test_rows"] or len(labels) != len(probabilities):
            raise ValueError("Test prediction counts do not match the saved metrics.")
        writer = csv.DictWriter(output, fieldnames=["row", "step", "type", "amount", "label", "probability"])
        writer.writeheader()
        total = 0
        counts = {"true_positives": 0, "true_negatives": 0, "false_positives": 0, "false_negatives": 0}
        threshold = float(metrics["frozen_validation_threshold"])
        for index, row in enumerate(csv.DictReader(stream)):
            if index >= len(labels) or int(row["isFraud"]) != int(labels[index]):
                raise ValueError("Test prediction labels do not match the transaction order.")
            probability = float(probabilities[index])
            if not np.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("Invalid test probability.")
            positive = probability >= threshold
            key = ("true_positives" if positive else "false_negatives") if int(labels[index]) else ("false_positives" if positive else "true_negatives")
            counts[key] += 1
            writer.writerow({"row": index, "step": row["step"], "type": row["type"], "amount": row["amount"],
                             "label": int(labels[index]), "probability": probability})
            total += 1
        if total != len(labels) or any(counts[key] != metrics[key] for key in counts):
            raise ValueError("Test predictions do not reconcile with saved confusion matrix.")


def main():
    run_dir = Path(sys.argv[1]).resolve()
    record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    record.update(status="running", started_at=timestamp(), pid=os.getpid())
    save(run_dir, record)
    try:
        metric_path = execute(run_dir, record)
        metrics = json.loads(metric_path.read_text(encoding="utf-8"))
        if metrics.get("split") != "test" or not all(key in metrics for key in ("f1_score", "precision", "recall")):
            raise ValueError("Final test metrics are incomplete.")
        if not record.get('catalog_version') and record["model"] not in ("risk_rules", "fixed_rules") and not record["model"].startswith(("ieee_", "elliptic_")):
            save_predictions(run_dir, record["model"], metrics)
        record.update(status="completed", metrics=metrics, metrics_file=str(metric_path.relative_to(run_dir)))
    except BaseException as error:
        traceback.print_exc()
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
    record["finished_at"] = timestamp()
    save(run_dir, record)
    if record["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
